"""Clinical image processing pipeline for Gemma 4 multimodal input."""

from __future__ import annotations

import base64
import io
import logging

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

GEMMA4_MAX_IMAGE_SIZE = 1024
MIN_CLINICAL_RESOLUTION = 200


class ClinicalImageProcessor:
    """Processes clinical images for Gemma 4 multimodal input."""

    def __init__(self) -> None:
        self._max_size = GEMMA4_MAX_IMAGE_SIZE

    def preprocess(self, image_b64: str) -> dict:
        """Decode base64 image, validate, resize, return metadata."""
        image_bytes = base64.b64decode(image_b64)
        img = Image.open(io.BytesIO(image_bytes))

        original_size = img.size
        img_format = (img.format or "JPEG").upper()
        if img_format == "JPG":
            img_format = "JPEG"

        # Convert to RGB if needed
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")

        # Resize to max dimension while preserving aspect ratio
        if max(img.size) > self._max_size:
            img.thumbnail((self._max_size, self._max_size), Image.LANCZOS)

        # Convert back to base64
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        processed_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "image_b64": processed_b64,
            "original_size": original_size,
            "processed_size": img.size,
            "format": "jpeg",
        }

    def prepare_for_gemma(self, image_b64: str) -> dict:
        """Format an image for Gemma 4's multimodal message content.

        Returns a content part dict for use in the messages array.
        """
        processed = self.preprocess(image_b64)
        return {
            "type": "image",
            "data": processed["image_b64"],
            "media_type": "image/jpeg",
        }

    def detect_clinical_region(self, image_b64: str) -> str:
        """Heuristic guess of body region from image properties."""
        try:
            image_bytes = base64.b64decode(image_b64)
            img = Image.open(io.BytesIO(image_bytes))
            width, height = img.size
            aspect_ratio = width / height if height > 0 else 1.0

            # Convert to RGB for analysis
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Sample center region for color analysis
            cx, cy = width // 2, height // 2
            sample_size = min(width, height) // 4
            region = img.crop((
                max(0, cx - sample_size),
                max(0, cy - sample_size),
                min(width, cx + sample_size),
                min(height, cy + sample_size),
            ))

            # Average color analysis
            pixels = list(region.getdata())
            if pixels:
                avg_r = sum(p[0] for p in pixels) / len(pixels)
                avg_g = sum(p[1] for p in pixels) / len(pixels)
                avg_b = sum(p[2] for p in pixels) / len(pixels)

                # Skin-tone detection (very rough heuristic)
                is_skin_tone = (avg_r > 100 and avg_r > avg_g > avg_b and
                                avg_r - avg_b > 20)

                if is_skin_tone:
                    if aspect_ratio > 1.5:
                        return "limb (arm or leg), lateral view"
                    elif aspect_ratio < 0.7:
                        return "torso or trunk region"
                    else:
                        return "skin surface, region unspecified"

            # General shape-based guesses
            if aspect_ratio > 1.8:
                return "elongated region (possibly limb)"
            elif aspect_ratio < 0.6:
                return "vertical region (possibly torso or face)"
            else:
                return "clinical region, unspecified"

        except Exception as e:
            logger.warning(f"Region detection failed: {e}")
            return "unable to determine region"

    def validate_image_safety(self, image_b64: str) -> tuple[bool, str]:
        """Basic safety checks on clinical images."""
        try:
            image_bytes = base64.b64decode(image_b64)
            img = Image.open(io.BytesIO(image_bytes))
            width, height = img.size

            # Check minimum resolution
            if width < MIN_CLINICAL_RESOLUTION or height < MIN_CLINICAL_RESOLUTION:
                return False, (
                    f"Image resolution too low ({width}x{height}). "
                    f"Minimum {MIN_CLINICAL_RESOLUTION}x{MIN_CLINICAL_RESOLUTION} required "
                    f"for clinical analysis."
                )

            # Check if it's an actual photo (not too uniform / not a solid color)
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Sample pixels and check variance
            pixels = list(img.getdata())
            if len(pixels) > 100:
                sample = pixels[::len(pixels) // 100]
                r_vals = [p[0] for p in sample]
                g_vals = [p[1] for p in sample]
                b_vals = [p[2] for p in sample]

                r_var = max(r_vals) - min(r_vals)
                g_var = max(g_vals) - min(g_vals)
                b_var = max(b_vals) - min(b_vals)

                if r_var < 10 and g_var < 10 and b_var < 10:
                    return False, "Image appears to be a solid color, not a clinical photo."

            return True, "Image passed safety validation"

        except Exception as e:
            return False, f"Invalid image data: {str(e)}"


def create_sample_placeholder(filename: str, label: str, size: tuple[int, int] = (400, 300)) -> None:
    """Create a placeholder PNG with a text label for sample images."""
    img = Image.new("RGB", size, color=(240, 240, 240))
    draw = ImageDraw.Draw(img)

    # Draw border
    draw.rectangle([0, 0, size[0] - 1, size[1] - 1], outline=(180, 180, 180), width=2)

    # Draw label text
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except (OSError, IOError):
        font = ImageFont.load_default()

    # Center the text
    bbox = draw.textbbox((0, 0), label, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2
    draw.text((x, y), label, fill=(100, 100, 100), font=font)

    # Add "SAMPLE" watermark
    draw.text((10, 10), "SAMPLE - Not a real clinical image", fill=(200, 100, 100), font=font)

    img.save(filename, "PNG")


if __name__ == "__main__":
    from pathlib import Path
    sample_dir = Path(__file__).resolve().parent.parent.parent / "data" / "sample_images"
    sample_dir.mkdir(parents=True, exist_ok=True)

    create_sample_placeholder(
        str(sample_dir / "sample_skin_lesion.png"),
        "Placeholder: Skin Lesion",
    )
    create_sample_placeholder(
        str(sample_dir / "sample_wound.png"),
        "Placeholder: Wound / Laceration",
    )
    create_sample_placeholder(
        str(sample_dir / "sample_eye_condition.png"),
        "Placeholder: Eye Condition",
    )
    print("Sample placeholder images created")
