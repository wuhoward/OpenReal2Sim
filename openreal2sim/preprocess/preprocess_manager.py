#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import sys
from pathlib import Path

# Ensure repo root is on sys.path so openreal2sim.utils can be imported
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


VALID_STAGES = ["all", "image_extraction", "inpainting", "depth_prediction"]


class PreprocessManager:
    def __init__(
        self,
        config_file: str = "config/config.yaml",
        key_name: str = None,
        stage: str = "all",
        cfg_dict: dict = None,
    ):
        """
        Parameters
        ----------
        cfg_dict:
            Optional in-memory config dict (same shape as config.yaml).
            When provided, *config_file* is ignored, allowing NPZ-based
            invocations to bypass the config file entirely.
        """
        self.base_dir = Path.cwd()
        self.key_name = key_name
        if stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage '{stage}'. Must be one of {VALID_STAGES}")
        self.stage = stage

        if cfg_dict is not None:
            # NPZ-based path: use the supplied in-memory config
            self.config_file = None
            self._cfg_dict = cfg_dict
        else:
            self.config_file = config_file
            self._cfg_dict = None
            # Verify config file exists
            config_path = self.base_dir / config_file
            if not config_path.is_file():
                raise FileNotFoundError(f"Config file not found: {config_path}")

    def image_extraction(self):
        from openreal2sim.preprocess.image_extraction import main as image_extraction_main
        image_extraction_main(self.config_file, self.key_name, cfg_dict=self._cfg_dict)

    def all_frame_inpainting(self):
        from openreal2sim.preprocess.all_frame_inpainting import all_frame_inpainting
        all_frame_inpainting(self.config_file, self.key_name, cfg_dict=self._cfg_dict)

    def depth_prediction(self):
        from openreal2sim.preprocess.depth_prediction import main as depth_prediction_main
        depth_prediction_main(self.config_file, self.key_name, cfg_dict=self._cfg_dict)

    def depth_calibration(self):
        from openreal2sim.preprocess.depth_calibration import main as depth_calibration_main
        depth_calibration_main(self.config_file, self.key_name, cfg_dict=self._cfg_dict)

    def sam3_segmentation(self):
        from openreal2sim.preprocess.sam3_segmentation import main as sam3_segmentation_main
        sam3_segmentation_main(self.config_file, self.key_name, cfg_dict=self._cfg_dict)

    def run(self):
        print(f"Starting Preprocess manager with config file {self.config_file}, stage: {self.stage}")
        try:
            if self.stage in ("all", "image_extraction"):
                self.image_extraction()
                #self.sam3_segmentation()
            if self.stage in ("all", "inpainting"):
                self.all_frame_inpainting()
                self.depth_prediction()
                self.depth_calibration()
            if self.stage in ("all", "depth_prediction"):
                self.depth_prediction()
                self.depth_calibration()
            return True

        except Exception as e:
            import traceback
            traceback.print_exc()
            return False


def main(
    config_file: str = "config/config.yaml",
    key_name: str = None,
    stage: str = "all",
    cfg_dict: dict = None,
):
    """Run the preprocessor.

    When *cfg_dict* is provided (e.g. from NPZ-based invocation) the
    *config_file* argument is ignored.
    """
    manager = PreprocessManager(
        config_file=config_file,
        key_name=key_name,
        stage=stage,
        cfg_dict=cfg_dict,
    )
    success = manager.run()
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OpenReal2Sim preprocessing manager."
    )
    # ── Config-file-based args (original) ────────────────────────────────────
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML config file with keys: [lab1, ...]",
    )
    parser.add_argument(
        "--key_name", type=str, default=None, help="Run only this key (config mode)"
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=VALID_STAGES,
        help="Stage to run: 'image_extraction', 'inpainting', "
             "'depth_prediction', or 'all' (default)",
    )
    # ── NPZ-based args (new) ─────────────────────────────────────────────────
    parser.add_argument(
        "--input-npz",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to a single .npz scene file. Mutually exclusive with --input-dir.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Directory containing .npz scene files (one per scene). "
             "All scenes are processed in sequence.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="External output root. Per-scene folders are created here and "
             "symlinked into {repo}/outputs/ so pipeline scripts find them.",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="GPU index to use (default: 0)",
    )
    args = parser.parse_args()

    if args.input_npz or args.input_dir:
        # ── NPZ-based multi-scene path ────────────────────────────────────
        from openreal2sim.utils.npz_io import setup_keys_from_npz_args
        keys, cfg_dict = setup_keys_from_npz_args(
            input_npz=args.input_npz,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            gpu=args.gpu,
            repo_root=_REPO_ROOT,
        )
        all_success = True
        for key in keys:
            print(f"\n[preprocess_manager] Processing scene: {key}")
            success = main(
                config_file=args.config,
                key_name=key,
                stage=args.stage,
                cfg_dict=cfg_dict,
            )
            all_success = all_success and success
        if not all_success:
            print(f"\n[Warning] Some scenes failed during preprocessing. The pipeline will continue with the successful ones.")
        sys.exit(0)
    else:
        # ── Original config-file path ─────────────────────────────────────
        success = main(args.config, args.key_name, args.stage)
        sys.exit(0 if success else 1)
