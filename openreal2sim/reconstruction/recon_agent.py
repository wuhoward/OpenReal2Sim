from pathlib import Path
import sys
import pickle
import yaml
import json
import argparse
import shutil

# Ensure repo root is importable for openreal2sim.utils
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modules.utils.compose_config import compose_configs
from modules.utils.notification import notify_started, notify_failed, notify_success

class ReconAgent:
    def __init__(self, stage=None, key=None, keys_override=None, cfg_dict=None):
        """Initialise the reconstruction agent.

        Parameters
        ----------
        keys_override:
            Optional list of scene key names.  When provided, overrides the
            ``keys`` list read from config.yaml.  Used by NPZ-based runs.
        cfg_dict:
            Optional in-memory config dict (same shape as config.yaml).
            When provided alongside *keys_override*, config.yaml is not read.
        """
        print('[Info] Initializing ReconAgent...')
        self.base_dir = Path.cwd()
        cfg_path = self.base_dir / "config" / "config.yaml"

        if keys_override is not None:
            # NPZ-based path: use supplied keys and config
            self.keys = list(keys_override)
            cfg = cfg_dict if cfg_dict is not None else yaml.safe_load(cfg_path.open("r"))
        elif key is not None:
            cfg = yaml.safe_load(cfg_path.open("r"))
            self.keys = [key]
        else:
            cfg = yaml.safe_load(cfg_path.open("r"))
            self.keys = cfg["keys"]

        self.key_cfgs = {key: compose_configs(key, cfg) for key in self.keys}
        self.key_scene_dicts = {}
        for key in self.keys:
            scene_pkl = self.base_dir / f'outputs/{key}/scene/scene.pkl'
            with open(scene_pkl, 'rb') as f:
                scene_dict = pickle.load(f)
            self.key_scene_dicts[key] = scene_dict
        self.stages = [
            "mask_propagation",
            "background_pixel_inpainting",
            "background_point_inpainting",
            "background_mesh_generation",
            "object_mesh_generation",
            "scenario_construction",
            "scenario_fdpose_optimization",
            "scenario_collision_optimization"
        ]
        if stage is not None:
            if "," in stage:
                self.stages = [s.strip() for s in stage.split(",")]
            elif stage in self.stages:
                start_idx = self.stages.index(stage)
                self.stages = self.stages[start_idx:]
            else:
                print(f"[Warning] Stage '{stage}' not found. It must be one of the {self.stages}. Running all stages by default.")
        print(f'[Info] ReconAgent initialized with stages: {self.stages}')
    
    def save_scene_dicts(self):
        for key, scene_dict in self.key_scene_dicts.items():
            with open(self.base_dir / f'outputs/{key}/scene/scene.pkl', 'wb') as f:
                pickle.dump(scene_dict, f)
        print('[Info] Scene dictionaries saved.')

    def save_assets(self):
        for key, scene_dict in self.key_scene_dicts.items():
            scene_json = scene_dict["info"]
            save_dir = self.base_dir / f'outputs/{key}/simulation'
            save_dir.mkdir(parents=True, exist_ok=True)

            background_image_path = self.base_dir / f'outputs/{key}/reconstruction/background.jpg'
            new_background_image_path = save_dir / 'background.jpg'
            scene_json["background_image"] = str(new_background_image_path)
            shutil.copy(background_image_path, new_background_image_path)

            if "registered" in scene_json.get("background", {}):
                bg_glb_path = scene_json["background"]["registered"]
                new_bg_glb_path = save_dir / Path(bg_glb_path).name
                scene_json["background"] = {"registered": str(new_bg_glb_path)}
                shutil.copy(bg_glb_path, new_bg_glb_path)

            if "scenario_collision_optimization" in self.stages:
                scene_glb_path = scene_json["scene_mesh"]["optimized"]
                new_scene_glb_path = save_dir / Path(scene_glb_path).name
                scene_json["scene_mesh"] = {"optimized": str(new_scene_glb_path)}
                shutil.copy(scene_glb_path, new_scene_glb_path)

            for oid, obj in scene_json.get("objects", {}).items():
                if "optimized" in obj:
                    obj_glb_path = obj["optimized"]
                    new_obj_glb_path = save_dir / Path(obj_glb_path).name
                    shutil.copy(obj_glb_path, new_obj_glb_path)
                if "fdpose_trajs" in obj:
                    obj_fdpose_trajs_path = obj["fdpose_trajs"]
                    new_obj_fdpose_trajs_path = save_dir / Path(obj_fdpose_trajs_path).name
                    shutil.copy(obj_fdpose_trajs_path, new_obj_fdpose_trajs_path)
                if "simple_trajs" in obj:
                    obj_simple_trajs_path = obj["simple_trajs"]
                    new_obj_simple_trajs_path = save_dir / Path(obj_simple_trajs_path).name
                    shutil.copy(obj_simple_trajs_path, new_obj_simple_trajs_path)
                if "hybrid_trajs" in obj:
                    obj_hybrid_trajs_path = obj["hybrid_trajs"]
                    new_obj_hybrid_trajs_path = save_dir / Path(obj_hybrid_trajs_path).name
                    shutil.copy(obj_hybrid_trajs_path, new_obj_hybrid_trajs_path)

                scene_json["objects"][oid] = {
                    "oid": obj["oid"],
                    "name": obj["name"],
                    "object_center": obj["object_center"],
                    "object_min": obj["object_min"],
                    "object_max": obj["object_max"],
                    "optimized": str(new_obj_glb_path),
                    "fdpose_trajs": str(new_obj_fdpose_trajs_path),
                    "simple_trajs": str(new_obj_simple_trajs_path),
                    "hybrid_trajs": str(new_obj_hybrid_trajs_path)
                }
            json_path = save_dir / "scene.json"
            with open(json_path, 'w') as f:
                json.dump(scene_json, f, indent=2)
        print('[Info] Scene JSON files saved.')

    def mask_propagation(self):
        from tools.segmentation_mask_propagation import mask_propagation
        self.key_scene_dicts = mask_propagation(self.keys, self.key_scene_dicts)
        print("[Info] Mask propagation completed.")

    def background_pixel_inpainting(self):
        from modules.background_pixel_inpainting import background_pixel_inpainting
        self.key_scene_dicts = background_pixel_inpainting(self.keys, self.key_scene_dicts, self.key_cfgs)
        print('[Info] Background inpainting completed.')

    def background_point_inpainting(self):
        from modules.background_point_inpainting import background_point_inpainting
        self.key_scene_dicts = background_point_inpainting(self.keys, self.key_scene_dicts, self.key_cfgs)
        print('[Info] Background point inpainting completed.')

    def background_mesh_generation(self):
        from modules.background_mesh_generation import background_mesh_generation
        self.key_scene_dicts = background_mesh_generation(self.keys, self.key_scene_dicts, self.key_cfgs)
        print('[Info] Background mesh generation completed.')

    def object_mesh_generation(self):
        from modules.object_mesh_generation import object_mesh_generation
        self.key_scene_dicts = object_mesh_generation(self.keys, self.key_scene_dicts, self.key_cfgs)
        print('[Info] Object mesh generation completed.')

    def scenario_construction(self):
        from modules.scenario_construction import scenario_construction
        self.key_scene_dicts = scenario_construction(self.keys, self.key_scene_dicts, self.key_cfgs)
        print('[Info] Scenario construction completed.')

    def scenario_fdpose_optimization(self):
        from modules.scenario_fdpose_optimization import scenario_fdpose_optimization
        self.key_scene_dicts = scenario_fdpose_optimization(self.keys, self.key_scene_dicts, self.key_cfgs)
        print('[Info] Scenario foundation pose optimization completed.')

    def scenario_collision_optimization(self):
        from modules.scenario_collision_optimization import scenario_collision_optimization
        self.key_scene_dicts = scenario_collision_optimization(self.keys, self.key_scene_dicts, self.key_cfgs)
        print('[Info] Scenario collision optimization completed.')

    def run(self):
        if "mask_propagation" in self.stages:
            self.mask_propagation()
        if "background_pixel_inpainting" in self.stages:
            self.background_pixel_inpainting()
        if "background_point_inpainting" in self.stages:
            self.background_point_inpainting()
        if "background_mesh_generation" in self.stages:
            self.background_mesh_generation()
        if "object_mesh_generation" in self.stages:
            self.object_mesh_generation()
        if "scenario_construction" in self.stages:
            self.scenario_construction()
        if "scenario_fdpose_optimization" in self.stages:
            self.scenario_fdpose_optimization()
        if "scenario_collision_optimization" in self.stages:
            self.scenario_collision_optimization()
        self.save_assets()
        print('[Info] ReconAgent run completed.')
        return self.key_scene_dicts

if __name__ == '__main__':
    args = argparse.ArgumentParser(
        description="OpenReal2Sim reconstruction agent."
    )
    # ── Original args ────────────────────────────────────────────────────────
    args.add_argument('--stage', type=str, default=None, help='Starting from a certain stage')
    args.add_argument('--key', type=str, default=None, help='Process a single key (config mode)')
    args.add_argument('--label', type=str, default=None, help='Optional label for notifications')
    # ── NPZ-based args (new) ────────────────────────────────────────────────
    args.add_argument('--input-npz', type=str, default=None, metavar='PATH',
                      help='Path to a single .npz scene file.')
    args.add_argument('--input-dir', type=str, default=None, metavar='DIR',
                      help='Directory containing .npz scene files (multi-scene).')
    args.add_argument('--output-dir', type=str, default=None, metavar='DIR',
                      help='External output root (per-scene symlinks created automatically).')
    args.add_argument('--gpu', type=str, default='0', help='GPU index (default: 0)')
    args = args.parse_args()

    if args.label:
        notify_started(args.label)

    try:
        if args.input_npz or args.input_dir:
            # ── NPZ-based multi-scene path ────────────────────────────────
            from openreal2sim.utils.npz_io import setup_keys_from_npz_args
            keys, cfg_dict = setup_keys_from_npz_args(
                input_npz=args.input_npz,
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                gpu=args.gpu,
                repo_root=_REPO_ROOT,
            )
            agent = ReconAgent(
                stage=args.stage,
                keys_override=keys,
                cfg_dict=cfg_dict,
            )
        else:
            # ── Original config-file path ────────────────────────────────
            agent = ReconAgent(stage=args.stage, key=args.key)

        scene_dicts = agent.run()

        if args.label:
            notify_success(args.label)
    except Exception as e:
        if args.label:
            notify_failed(args.label)
        raise
