# Adapted from https://github.com/guoyww/AnimateDiff/blob/main/animatediff/pipelines/pipeline_animation.py

import inspect
import math
import os
import shutil
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional, Union
import subprocess

import numpy as np
import torch
import torchvision
from torchvision import transforms

from packaging import version

from diffusers.configuration_utils import FrozenDict
from diffusers.models import AutoencoderKL
from diffusers.pipelines import DiffusionPipeline
from diffusers.schedulers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    LMSDiscreteScheduler,
    PNDMScheduler,
)
from diffusers.utils import deprecate, logging

from einops import rearrange
import cv2
import kornia

from ..models.unet import UNet3DConditionModel
from ..utils.util import read_video, read_audio, write_video, check_ffmpeg_installed
from ..utils.image_processor import ImageProcessor, load_fixed_mask, FaceNotDetectedError
from ..utils.face_detector import FaceDetector
from ..whisper.audio2feature import Audio2Feature
import tqdm
import soundfile as sf

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

# Whisper's transcribe() installs hooks on the shared model, so audio feature extraction runs one at a time.
_AUDIO_ENCODER_LOCK = threading.Lock()
_FACE_DETECTOR_INIT_LOCK = threading.Lock()


class LipsyncPipeline(DiffusionPipeline):
    _optional_components = []

    def __init__(
            self,
            vae: AutoencoderKL,
            audio_encoder: Audio2Feature,
            unet: UNet3DConditionModel,
            scheduler: Union[
                DDIMScheduler,
                PNDMScheduler,
                LMSDiscreteScheduler,
                EulerDiscreteScheduler,
                EulerAncestralDiscreteScheduler,
                DPMSolverMultistepScheduler,
            ],
    ):
        super().__init__()

        if hasattr(scheduler.config, "steps_offset") and scheduler.config.steps_offset != 1:
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} is outdated. `steps_offset`"
                f" should be set to 1 instead of {scheduler.config.steps_offset}. Please make sure "
                "to update the config accordingly as leaving `steps_offset` might led to incorrect results"
                " in future versions. If you have downloaded this checkpoint from the Hugging Face Hub,"
                " it would be very nice if you could open a Pull request for the `scheduler/scheduler_config.json`"
                " file"
            )
            deprecate("steps_offset!=1", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(scheduler.config)
            new_config["steps_offset"] = 1
            scheduler._internal_dict = FrozenDict(new_config)

        if hasattr(scheduler.config, "clip_sample") and scheduler.config.clip_sample is True:
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} has not set the configuration `clip_sample`."
                " `clip_sample` should be set to False in the configuration file. Please make sure to update the"
                " config accordingly as not setting `clip_sample` in the config might lead to incorrect results in"
                " future versions. If you have downloaded this checkpoint from the Hugging Face Hub, it would be very"
                " nice if you could open a Pull request for the `scheduler/scheduler_config.json` file"
            )
            deprecate("clip_sample not set", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(scheduler.config)
            new_config["clip_sample"] = False
            scheduler._internal_dict = FrozenDict(new_config)

        is_unet_version_less_0_9_0 = hasattr(unet.config, "_diffusers_version") and version.parse(
            version.parse(unet.config._diffusers_version).base_version
        ) < version.parse("0.9.0.dev0")
        is_unet_sample_size_less_64 = hasattr(unet.config, "sample_size") and unet.config.sample_size < 64
        if is_unet_version_less_0_9_0 and is_unet_sample_size_less_64:
            deprecation_message = (
                "The configuration file of the unet has set the default `sample_size` to smaller than"
                " 64 which seems highly unlikely. If your checkpoint is a fine-tuned version of any of the"
                " following: \n- CompVis/stable-diffusion-v1-4 \n- CompVis/stable-diffusion-v1-3 \n-"
                " CompVis/stable-diffusion-v1-2 \n- CompVis/stable-diffusion-v1-1 \n- runwayml/stable-diffusion-v1-5"
                " \n- runwayml/stable-diffusion-inpainting \n you should change 'sample_size' to 64 in the"
                " configuration file. Please make sure to update the config accordingly as leaving `sample_size=32`"
                " in the config might lead to incorrect results in future versions. If you have downloaded this"
                " checkpoint from the Hugging Face Hub, it would be very nice if you could open a Pull request for"
                " the `unet/config.json` file"
            )
            deprecate("sample_size<64", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(unet.config)
            new_config["sample_size"] = 64
            unet._internal_dict = FrozenDict(new_config)

        self.register_modules(
            vae=vae,
            audio_encoder=audio_encoder,
            unet=unet,
            scheduler=scheduler,
        )

        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)

        self.set_progress_bar_config(desc="Steps")

    def enable_vae_slicing(self):
        self.vae.enable_slicing()

    def disable_vae_slicing(self):
        self.vae.disable_slicing()

    @property
    def _execution_device(self):
        if self.device != torch.device("meta") or not hasattr(self.unet, "_hf_hook"):
            return self.device
        for module in self.unet.modules():
            if (
                    hasattr(module, "_hf_hook")
                    and hasattr(module._hf_hook, "execution_device")
                    and module._hf_hook.execution_device is not None
            ):
                return torch.device(module._hf_hook.execution_device)
        return self.device

    def decode_latents(self, latents):
        latents = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
        latents = rearrange(latents, "b c f h w -> (b f) c h w")
        decoded_latents = self.vae.decode(latents).sample
        return decoded_latents

    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://arxiv.org/abs/2010.02502
        # and should be between [0, 1]

        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    def check_inputs(self, height, width, callback_steps):
        assert height == width, "Height and width must be equal"

        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if (callback_steps is None) or (
                callback_steps is not None and (not isinstance(callback_steps, int) or callback_steps <= 0)
        ):
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"
                f" {type(callback_steps)}."
            )

    def prepare_latents(self, num_frames, num_channels_latents, height, width, dtype, device, generator):
        shape = (
            1,
            num_channels_latents,
            1,
            height // self.vae_scale_factor,
            width // self.vae_scale_factor,
        )  # (b, c, f, h, w)
        rand_device = "cpu" if device.type == "mps" else device
        latents = torch.randn(shape, generator=generator, device=rand_device, dtype=dtype).to(device)
        latents = latents.repeat(1, 1, num_frames, 1, 1)

        # scale the initial noise by the standard deviation required by the scheduler
        latents = latents * self.scheduler.init_noise_sigma
        return latents

    def prepare_mask_latents(
            self, mask, masked_image, height, width, dtype, device, generator, do_classifier_free_guidance
    ):
        # resize the mask to latents shape as we concatenate the mask to the latents
        # we do that before converting to dtype to avoid breaking in case we're using cpu_offload
        # and half precision
        mask = torch.nn.functional.interpolate(
            mask, size=(height // self.vae_scale_factor, width // self.vae_scale_factor)
        )
        masked_image = masked_image.to(device=device, dtype=dtype)

        # encode the mask image into latents space so we can concatenate it to the latents
        masked_image_latents = self.vae.encode(masked_image).latent_dist.sample(generator=generator)
        masked_image_latents = (masked_image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor

        # aligning device to prevent device errors when concating it with the latent model input
        masked_image_latents = masked_image_latents.to(device=device, dtype=dtype)
        mask = mask.to(device=device, dtype=dtype)

        # assume batch size = 1
        mask = rearrange(mask, "f c h w -> 1 c f h w")
        masked_image_latents = rearrange(masked_image_latents, "f c h w -> 1 c f h w")

        mask = torch.cat([mask] * 2) if do_classifier_free_guidance else mask
        masked_image_latents = (
            torch.cat([masked_image_latents] * 2) if do_classifier_free_guidance else masked_image_latents
        )
        return mask, masked_image_latents

    def prepare_image_latents(self, images, device, dtype, generator, do_classifier_free_guidance):
        images = images.to(device=device, dtype=dtype)
        image_latents = self.vae.encode(images).latent_dist.sample(generator=generator)
        image_latents = (image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        image_latents = rearrange(image_latents, "f c h w -> 1 c f h w")
        image_latents = torch.cat([image_latents] * 2) if do_classifier_free_guidance else image_latents

        return image_latents

    def set_progress_bar_config(self, **kwargs):
        if not hasattr(self, "_progress_bar_config"):
            self._progress_bar_config = {}
        self._progress_bar_config.update(kwargs)

    @staticmethod
    def paste_surrounding_pixels_back(decoded_latents, pixel_values, masks, device, weight_dtype):
        # Paste the surrounding pixels back, because we only want to change the mouth region
        pixel_values = pixel_values.to(device=device, dtype=weight_dtype)
        masks = masks.to(device=device, dtype=weight_dtype)
        combined_pixel_values = decoded_latents * masks + pixel_values * (1 - masks)
        return combined_pixel_values

    @staticmethod
    def pixel_values_to_images(pixel_values: torch.Tensor):
        pixel_values = rearrange(pixel_values, "f c h w -> f h w c")
        pixel_values = (pixel_values / 2 + 0.5).clamp(0, 1)
        images = (pixel_values * 255).to(torch.uint8)
        images = images.cpu().numpy()
        return images

    # ------------------------------------------------------------------
    # Shared face detector
    # ------------------------------------------------------------------
    def _get_face_detector(self):
        """Load the InsightFace detector once and share it between jobs (ONNX Runtime sessions are thread-safe)."""
        detector = getattr(self, "_shared_face_detector", None)
        if detector is None:
            with _FACE_DETECTOR_INIT_LOCK:
                detector = getattr(self, "_shared_face_detector", None)
                if detector is None:
                    detector = FaceDetector(device="cuda")
                    self._shared_face_detector = detector
        return detector

    def _new_image_processor(self, height: int, mask_image_path: str) -> ImageProcessor:
        # One ImageProcessor per job: its AlignRestore keeps landmark smoothing state for one video.
        mask_image = load_fixed_mask(height, mask_image_path)
        return ImageProcessor(height, device="cuda", mask_image=mask_image, face_detector=self._get_face_detector())

    # ------------------------------------------------------------------
    # Face alignment and paste-back
    # ------------------------------------------------------------------
    def affine_transform_video(self, video_frames: np.ndarray, image_processor: ImageProcessor):
        faces = []
        boxes = []
        affine_matrices = []
        no_face = []
        print(f"Affine transforming {len(video_frames)} faces...")
        for frame in tqdm.tqdm(video_frames):
            try:
                face, box, affine_matrix = image_processor.affine_transform(frame)
            except FaceNotDetectedError:
                face, box, affine_matrix = None, None, None
            faces.append(face)
            boxes.append(box)
            affine_matrices.append(affine_matrix)
            no_face.append(face is None)

        valid = [i for i, face in enumerate(faces) if face is not None]
        if not valid:
            raise FaceNotDetectedError("Face not detected in any frame")

        if len(valid) < len(faces):
            # The model still needs an input for frames without a face, so borrow the nearest frame
            # that has one. These frames are passed through unchanged in restore_video.
            valid_idx = np.array(valid)
            for i in range(len(faces)):
                if faces[i] is None:
                    nearest = int(valid_idx[np.argmin(np.abs(valid_idx - i))])
                    faces[i] = faces[nearest]
                    boxes[i] = boxes[nearest]
                    affine_matrices[i] = affine_matrices[nearest]
            print(f"No face in {len(faces) - len(valid)}/{len(faces)} frames, passing those frames through")

        faces = torch.stack(faces)
        return faces, boxes, affine_matrices, no_face

    @staticmethod
    def _uint8_faces_to_cpu(pixel_values: torch.Tensor) -> torch.Tensor:
        """[-1, 1] float faces on the GPU -> uint8 (f, c, h, w) on the CPU, so GPU memory is free for the next job."""
        return ((pixel_values.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).cpu()

    @staticmethod
    def _region_to_frame(region: torch.Tensor, height: int, width: int, affine_matrix, frame_hw,
                         paste_weight: Optional[torch.Tensor] = None) -> np.ndarray:
        """
        Warp the generated-region mask from aligned-face space back into frame space (same warp as restore_img).
        paste_weight is restore_img's soft mask, so the result is exactly how much generated content each pixel holds.
        """
        h, w = frame_hw
        resized = torch.nn.functional.interpolate(region, size=(height, width), mode="bilinear", align_corners=False)
        if isinstance(affine_matrix, np.ndarray):
            affine_matrix = torch.from_numpy(affine_matrix).unsqueeze(0)
        affine_matrix = affine_matrix.to(device=resized.device, dtype=resized.dtype)
        inv_affine_matrix = kornia.geometry.transform.invert_affine_transform(affine_matrix)
        warped = kornia.geometry.transform.warp_affine(
            resized, inv_affine_matrix, (h, w), mode="bilinear", padding_mode="zeros"
        )
        warped = warped[0, 0]
        if paste_weight is not None:
            warped = warped * paste_weight.to(device=warped.device, dtype=warped.dtype)
        return (warped.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()

    def restore_video(
            self,
            faces: torch.Tensor,
            video_frames: np.ndarray,
            boxes: list,
            affine_matrices: list,
            image_processor: ImageProcessor,
            no_face: Optional[List[bool]] = None,
            return_masks: bool = False,
    ):
        """
        Paste the synced faces back into the video frames.

        faces: uint8 (f, c, h, w) on the CPU, as stored by denoise_job.
        Returns (frames, masks). masks is None unless return_masks=True; each mask is uint8 (h, w) and marks
        the pixels the model generated (the mouth area), in frame coordinates.
        """
        video_frames = video_frames[: len(faces)]
        restorer = image_processor.restorer
        out_frames = []
        masks = [] if return_masks else None

        region = None
        if return_masks:
            # mask_image is 1 where the input face is kept and 0 where the model generates pixels.
            region = (1.0 - image_processor.mask_image[0:1].float()).clamp(0, 1).unsqueeze(0)
            region = region.to(device=restorer.device, dtype=restorer.dtype)

        print(f"Restoring {len(faces)} faces...")
        for index, face in enumerate(tqdm.tqdm(faces)):
            frame = video_frames[index]
            if no_face is not None and no_face[index]:
                out_frames.append(frame)
                if return_masks:
                    masks.append(np.zeros(frame.shape[:2], dtype=np.uint8))
                continue

            x1, y1, x2, y2 = boxes[index]
            height = int(y2 - y1)
            width = int(x2 - x1)
            face = face.to(device=restorer.device).float() / 127.5 - 1.0
            face = face.to(dtype=restorer.dtype)
            face = torchvision.transforms.functional.resize(
                face, size=(height, width), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
            )
            if return_masks:
                out_frame, paste_weight = restorer.restore_img(
                    frame, face, affine_matrices[index], return_soft_mask=True
                )
                masks.append(self._region_to_frame(
                    region, height, width, affine_matrices[index], frame.shape[:2], paste_weight
                ))
            else:
                out_frame = restorer.restore_img(frame, face, affine_matrices[index])
            out_frames.append(out_frame)

        out_frames = np.stack(out_frames, axis=0)
        if return_masks:
            masks = np.stack(masks, axis=0)
        return out_frames, masks

    def loop_video(self, whisper_chunks: list, video_frames: np.ndarray, image_processor: ImageProcessor):
        # If the audio is longer than the video, we need to loop the video
        if len(whisper_chunks) > len(video_frames):
            faces, boxes, affine_matrices, no_face = self.affine_transform_video(video_frames, image_processor)
            num_loops = math.ceil(len(whisper_chunks) / len(video_frames))
            loop_video_frames = []
            loop_faces = []
            loop_boxes = []
            loop_affine_matrices = []
            loop_no_face = []
            for i in range(num_loops):
                if i % 2 == 0:
                    loop_video_frames.append(video_frames)
                    loop_faces.append(faces)
                    loop_boxes += boxes
                    loop_affine_matrices += affine_matrices
                    loop_no_face += no_face
                else:
                    loop_video_frames.append(video_frames[::-1])
                    loop_faces.append(faces.flip(0))
                    loop_boxes += boxes[::-1]
                    loop_affine_matrices += affine_matrices[::-1]
                    loop_no_face += no_face[::-1]

            video_frames = np.concatenate(loop_video_frames, axis=0)[: len(whisper_chunks)]
            faces = torch.cat(loop_faces, dim=0)[: len(whisper_chunks)]
            boxes = loop_boxes[: len(whisper_chunks)]
            affine_matrices = loop_affine_matrices[: len(whisper_chunks)]
            no_face = loop_no_face[: len(whisper_chunks)]
        else:
            video_frames = video_frames[: len(whisper_chunks)]
            faces, boxes, affine_matrices, no_face = self.affine_transform_video(video_frames, image_processor)

        return video_frames, faces, boxes, affine_matrices, no_face

    # ------------------------------------------------------------------
    # Split pipeline: prepare_job (CPU + face detection) -> denoise_job (GPU, caller serialises)
    # -> finish_job (paste-back). Only denoise_job touches shared state (scheduler, DeepCache, RNG).
    # ------------------------------------------------------------------
    def _extract_whisper_chunks(self, audio_path: str, video_fps: int) -> list:
        # Whisper's transcribe installs KV-cache hooks on the shared model, so it must not run concurrently.
        with _AUDIO_ENCODER_LOCK:
            whisper_feature = self.audio_encoder.audio2feat(audio_path)
        whisper_chunks = self.audio_encoder.feature2chunks(feature_array=whisper_feature, fps=video_fps)
        if not whisper_chunks:
            raise RuntimeError(f"No audio features extracted from {audio_path}")
        return whisper_chunks

    @torch.no_grad()
    def prepare_job(
            self,
            video_frames: np.ndarray,
            audio_path: str,
            num_frames: int = 16,
            video_fps: int = 25,
            height: Optional[int] = None,
            width: Optional[int] = None,
            mask_image_path: str = "latentsync/utils/mask.png",
    ) -> "LipsyncJob":
        """Audio features, face detection and alignment. Safe to run in parallel with another job's denoise_job."""
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor
        self.check_inputs(height, width, 1)
        if video_frames is None or len(video_frames) == 0:
            raise RuntimeError("No video frames to process")

        image_processor = self._new_image_processor(height, mask_image_path)
        whisper_chunks = self._extract_whisper_chunks(audio_path, video_fps)

        video_frames, faces, boxes, affine_matrices, no_face = self.loop_video(
            whisper_chunks, video_frames, image_processor
        )

        original_num_chunks = len(whisper_chunks)
        remainder = original_num_chunks % num_frames
        if remainder != 0:
            pad_count = num_frames - remainder
            whisper_chunks = whisper_chunks + [whisper_chunks[-1]] * pad_count
            faces = torch.cat([faces, faces[-1:].repeat(pad_count, 1, 1, 1)], dim=0)
            video_frames = np.concatenate([video_frames, np.stack([video_frames[-1]] * pad_count)], axis=0)
            boxes = boxes + [boxes[-1]] * pad_count
            affine_matrices = affine_matrices + [affine_matrices[-1]] * pad_count
            no_face = no_face + [no_face[-1]] * pad_count

        return LipsyncJob(
            image_processor=image_processor,
            video_frames=video_frames,
            faces=faces,
            boxes=boxes,
            affine_matrices=affine_matrices,
            no_face=no_face,
            whisper_chunks=whisper_chunks,
            original_num_chunks=original_num_chunks,
            num_frames=num_frames,
            video_fps=video_fps,
            height=height,
            width=width,
        )

    @torch.no_grad()
    def prepare_warmup_job(
            self,
            audio_path: str,
            num_frames: int = 16,
            height: Optional[int] = None,
            width: Optional[int] = None,
            mask_image_path: str = "latentsync/utils/mask.png",
    ) -> "LipsyncJob":
        """One chunk of random face pixels with real audio features. Runs VAE, UNet and DeepCache without a face video."""
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor
        image_processor = self._new_image_processor(height, mask_image_path)
        whisper_chunks = self._extract_whisper_chunks(audio_path, 25)[:num_frames]
        whisper_chunks = whisper_chunks + [whisper_chunks[-1]] * (num_frames - len(whisper_chunks))
        faces = torch.randint(0, 256, (num_frames, 3, height, width), dtype=torch.uint8)
        return LipsyncJob(
            image_processor=image_processor,
            video_frames=None,
            faces=faces,
            boxes=None,
            affine_matrices=None,
            no_face=[False] * num_frames,
            whisper_chunks=whisper_chunks,
            original_num_chunks=num_frames,
            num_frames=num_frames,
            video_fps=25,
            height=height,
            width=width,
        )

    @torch.no_grad()
    def denoise_job(
            self,
            job: "LipsyncJob",
            num_inference_steps: int = 20,
            guidance_scale: float = 1.5,
            weight_dtype: Optional[torch.dtype] = torch.float16,
            eta: float = 0.0,
            generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
            callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
            callback_steps: Optional[int] = 1,
    ) -> None:
        """
        The GPU part. NOT thread-safe: the scheduler, DeepCache state and the global RNG are shared,
        so callers must run one denoise_job at a time. Results are stored on job.synced_faces (uint8, CPU).
        """
        is_train = self.unet.training
        self.unet.eval()

        device = self._execution_device
        height, width, num_frames = job.height, job.width, job.num_frames
        self.set_progress_bar_config(desc=f"Sample frames: {num_frames}")

        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        do_classifier_free_guidance = guidance_scale > 1.0

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        num_channels_latents = self.vae.config.latent_channels
        all_latents = self.prepare_latents(
            len(job.whisper_chunks),
            num_channels_latents,
            height,
            width,
            weight_dtype,
            device,
            generator,
        )

        synced_faces = []
        num_inferences = math.ceil(len(job.whisper_chunks) / num_frames)
        for i in tqdm.tqdm(range(num_inferences), desc="Doing inference..."):
            if self.unet.add_audio_layer:
                audio_embeds = torch.stack(job.whisper_chunks[i * num_frames: (i + 1) * num_frames])
                audio_embeds = audio_embeds.to(device, dtype=weight_dtype)
                if do_classifier_free_guidance:
                    null_audio_embeds = torch.zeros_like(audio_embeds)
                    audio_embeds = torch.cat([null_audio_embeds, audio_embeds])
            else:
                audio_embeds = None
            inference_faces = job.faces[i * num_frames: (i + 1) * num_frames]
            latents = all_latents[:, :, i * num_frames: (i + 1) * num_frames]
            ref_pixel_values, masked_pixel_values, masks = job.image_processor.prepare_masks_and_masked_images(
                inference_faces, affine_transform=False
            )

            # 7. Prepare mask latent variables
            mask_latents, masked_image_latents = self.prepare_mask_latents(
                masks,
                masked_pixel_values,
                height,
                width,
                weight_dtype,
                device,
                generator,
                do_classifier_free_guidance,
            )

            # 8. Prepare image latents
            ref_latents = self.prepare_image_latents(
                ref_pixel_values,
                device,
                weight_dtype,
                generator,
                do_classifier_free_guidance,
            )

            # 9. Denoising loop
            num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
            with self.progress_bar(total=num_inference_steps) as progress_bar:
                for j, t in enumerate(timesteps):
                    # expand the latents if we are doing classifier free guidance
                    unet_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents

                    unet_input = self.scheduler.scale_model_input(unet_input, t)

                    # concat latents, mask, masked_image_latents in the channel dimension
                    unet_input = torch.cat([unet_input, mask_latents, masked_image_latents, ref_latents], dim=1)

                    # predict the noise residual
                    noise_pred = self.unet(unet_input, t, encoder_hidden_states=audio_embeds).sample

                    # perform guidance
                    if do_classifier_free_guidance:
                        noise_pred_uncond, noise_pred_audio = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_audio - noise_pred_uncond)

                    # compute the previous noisy sample x_t -> x_t-1
                    latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs).prev_sample

                    # call the callback, if provided
                    if j == len(timesteps) - 1 or ((j + 1) > num_warmup_steps and (j + 1) % self.scheduler.order == 0):
                        progress_bar.update()
                        if callback is not None and j % callback_steps == 0:
                            callback(j, t, latents)

            # Recover the pixel values
            decoded_latents = self.decode_latents(latents)

            decoded_latents = self.paste_surrounding_pixels_back(
                decoded_latents, ref_pixel_values, 1 - masks, device, weight_dtype
            )
            synced_faces.append(self._uint8_faces_to_cpu(decoded_latents))

        job.synced_faces = torch.cat(synced_faces)

        if is_train:
            self.unet.train()

    @torch.no_grad()
    def finish_job(self, job: "LipsyncJob", return_masks: bool = False):
        """Paste the synced faces back. Safe to run in parallel with another job's denoise_job."""
        if job.synced_faces is None:
            raise RuntimeError("denoise_job must run before finish_job")
        frames, masks = self.restore_video(
            job.synced_faces,
            job.video_frames,
            job.boxes,
            job.affine_matrices,
            job.image_processor,
            no_face=job.no_face,
            return_masks=return_masks,
        )
        n = job.original_num_chunks
        frames = frames[:n]
        if masks is not None:
            masks = masks[:n]
        return frames, masks, list(job.no_face[:n])

    @torch.no_grad()
    def __call__(
            self,
            video_path: str,
            audio_path: str,
            video_out_path: str,
            num_frames: int = 16,
            video_fps: int = 25,
            audio_sample_rate: int = 16000,
            height: Optional[int] = None,
            width: Optional[int] = None,
            num_inference_steps: int = 30,
            guidance_scale: float = 1.7,
            weight_dtype: Optional[torch.dtype] = torch.float16,
            eta: float = 0.0,
            mask_image_path: str = "latentsync/utils/mask.png",
            temp_dir: str = "temp",
            generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
            callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
            callback_steps: Optional[int] = 1,
            skip_merge_audio: bool = False,
            **kwargs,
    ):
        """Single-call version used by the scripts. Not thread-safe; services should use the split methods."""
        check_ffmpeg_installed()
        self.check_inputs(
            height or self.unet.config.sample_size * self.vae_scale_factor,
            width or self.unet.config.sample_size * self.vae_scale_factor,
            callback_steps,
        )

        video_frames = read_video(video_path=video_path, use_decord=False, change_fps=False)
        job = self.prepare_job(
            video_frames,
            audio_path,
            num_frames=num_frames,
            video_fps=video_fps,
            height=height,
            width=width,
            mask_image_path=mask_image_path,
        )
        self.denoise_job(
            job,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            weight_dtype=weight_dtype,
            eta=eta,
            generator=generator,
            callback=callback,
            callback_steps=callback_steps,
        )
        synced_video_frames, _, _ = self.finish_job(job)

        audio_samples = read_audio(audio_path)
        audio_samples_remain_length = int(synced_video_frames.shape[0] / video_fps * audio_sample_rate)
        audio_samples = audio_samples[:audio_samples_remain_length].cpu().numpy()

        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir, exist_ok=True)

        if not skip_merge_audio:
            write_video(os.path.join(temp_dir, "video.mp4"), synced_video_frames, fps=video_fps)

            sf.write(os.path.join(temp_dir, "audio.wav"), audio_samples, audio_sample_rate)

            command = f"ffmpeg -y -loglevel error -nostdin -i {os.path.join(temp_dir, 'video.mp4')} -i {os.path.join(temp_dir, 'audio.wav')} -c:v libx264 -crf 15 -c:a aac -q:v 0 -q:a 0 {video_out_path}"
            subprocess.run(command, shell=True)
        else:
            write_video(video_out_path, synced_video_frames, fps=video_fps)

            sf.write(os.path.join(temp_dir, "audio.wav"), audio_samples, audio_sample_rate)

        return


@dataclass
class LipsyncJob:
    """State of one video between prepare_job, denoise_job and finish_job."""
    image_processor: ImageProcessor
    video_frames: Optional[np.ndarray]
    faces: torch.Tensor
    boxes: Optional[list]
    affine_matrices: Optional[list]
    no_face: List[bool]
    whisper_chunks: list
    original_num_chunks: int
    num_frames: int
    video_fps: int
    height: int
    width: int
    synced_faces: Optional[torch.Tensor] = None
