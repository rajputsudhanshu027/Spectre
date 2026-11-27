import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import relative_depth_processing as processing


class RelativeDepthProcessingTests(unittest.TestCase):
    def test_single_image_writes_all_current_artifact_formats(self):
        depth = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        calls = []

        def predictor(image, kind, encoder, *, input_size, progress):
            calls.append((image, kind, encoder, input_size, progress))
            return depth

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(processing.tempfile, "tempdir", temporary_directory):
                with patch.object(
                    processing,
                    "colorize_depth",
                    return_value=np.full((2, 2, 3), 127, dtype=np.uint8),
                ) as colorizer:
                    result = processing.process_relative_image(
                        np.zeros((2, 2, 3), dtype=np.uint8),
                        "vits",
                        518,
                        predictor,
                    )

            colorizer.assert_called_once_with(depth, "Spectral_r")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1:4], ("relative", "vits", 518))
            self.assertTrue(Path(result.color_path).is_file())
            self.assertEqual(np.asarray(Image.open(result.color_path)).shape, (2, 2, 3))
            self.assertEqual(np.asarray(Image.open(result.gray_path)).dtype, np.uint8)
            self.assertEqual(np.asarray(Image.open(result.gray_16_path)).dtype, np.uint16)
            np.testing.assert_array_equal(np.load(result.raw_path), depth)

    def test_batch_zip_has_current_artifact_names_and_encodings(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "sample.png"
            Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image_path)
            depth = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            progress_updates = []

            def predictor(image, kind, encoder, *, input_size, progress):
                self.assertEqual((kind, encoder, input_size), ("relative", "vits", 518))
                return depth

            with patch.object(processing.tempfile, "tempdir", temporary_directory):
                with patch.object(
                    processing,
                    "colorize_depth",
                    return_value=np.full((2, 2, 3), 127, dtype=np.uint8),
                ) as colorizer:
                    archive_path = processing.process_relative_image_batch(
                        [str(image_path)],
                        "vits",
                        518,
                        predictor,
                        progress=lambda fraction, desc: progress_updates.append((fraction, desc)),
                    )

            colorizer.assert_called_once_with(depth, "Spectral_r")
            with zipfile.ZipFile(archive_path) as archive:
                self.assertEqual(
                    archive.namelist(),
                    ["001_sample_color.png", "001_sample_gray.png", "001_sample_16bit.png"],
                )
                self.assertEqual(np.asarray(Image.open(archive.open("001_sample_gray.png"))).dtype, np.uint8)
                self.assertEqual(np.asarray(Image.open(archive.open("001_sample_16bit.png"))).dtype, np.uint16)
            self.assertEqual(progress_updates, [(1.0, "Processed 1 of 1 images")])

    def test_batch_failure_removes_partial_zip(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_paths = []
            for name in ("first.png", "second.png"):
                image_path = Path(temporary_directory) / name
                Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image_path)
                image_paths.append(str(image_path))

            predictions = iter((np.ones((2, 2), dtype=np.float32), RuntimeError("prediction failed")))

            def predictor(*args, **kwargs):
                prediction = next(predictions)
                if isinstance(prediction, Exception):
                    raise prediction
                return prediction

            with patch.object(processing.tempfile, "tempdir", temporary_directory):
                with patch.object(
                    processing,
                    "colorize_depth",
                    return_value=np.full((2, 2, 3), 127, dtype=np.uint8),
                ):
                    with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                        processing.process_relative_image_batch(
                            image_paths,
                            "vits",
                            518,
                            predictor,
                        )

            self.assertEqual(list(Path(temporary_directory).glob("depthwise_*.zip")), [])


if __name__ == "__main__":
    unittest.main()
