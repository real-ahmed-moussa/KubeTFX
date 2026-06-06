import os
import argparse
from absl import logging

from kfp import onprem
from tfx.orchestration.kubeflow import kubeflow_dag_runner
from tfx.orchestration import pipeline

from base_pipeline import init_components


PIPELINE_NAME = "tfx_pipeline_kubeflow"

PERSISTENT_VOLUME_CLAIM = "tfx-pvc"
PERSISTENT_VOLUME = "tfx-pv"
PERSISTENT_VOLUME_MOUNT = "/home/ahmedmoussa/kf_tfx/pl_comps"

OUTPUT_DIR = "/home/ahmedmoussa/kf_tfx/pl_yaml_output"

DATA_DIR = os.path.join(PERSISTENT_VOLUME_MOUNT, "data")
MODULE_FILE = os.path.join(PERSISTENT_VOLUME_MOUNT, "module.py")

OUTPUT_BASE = os.path.join(PERSISTENT_VOLUME_MOUNT, "output")
SERVING_MODEL_DIR = os.path.join(OUTPUT_BASE, "serving_model_dir")


def init_kubeflow_pipeline(
    components: list,
    pipeline_root: str,
    direct_num_workers: int,
) -> pipeline.Pipeline:
    logging.info(f"Pipeline root set to: {pipeline_root}")
    beam_args = [
        f"--direct_num_workers={direct_num_workers}",
        "--direct_running_mode=multi_processing",
    ]
    return pipeline.Pipeline(
        pipeline_name=PIPELINE_NAME,
        pipeline_root=pipeline_root,
        components=components,
        beam_pipeline_args=beam_args,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile and submit KubeTFX pipeline.")
    parser.add_argument("--training-steps", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    logging.set_verbosity(logging.INFO)

    args = parse_args()

    metadata_config = kubeflow_dag_runner.get_default_kubeflow_metadata_config()

    components = init_components(
        data_dir=DATA_DIR,
        module_file=MODULE_FILE,
        serving_model_dir=SERVING_MODEL_DIR,
        training_steps=args.training_steps,
        eval_steps=args.eval_steps,
    )

    runner_config = kubeflow_dag_runner.KubeflowDagRunnerConfig(
        kubeflow_metadata_config=metadata_config,
        pipeline_operator_funcs=(
            kubeflow_dag_runner.get_default_pipeline_operator_funcs() + [
                onprem.mount_pvc(
                    PERSISTENT_VOLUME_CLAIM,
                    PERSISTENT_VOLUME,
                    PERSISTENT_VOLUME_MOUNT,
                )
            ]
        ),
    )

    p = init_kubeflow_pipeline(components, OUTPUT_BASE, direct_num_workers=0)
    output_filename = f"{PIPELINE_NAME}.yaml"
    kubeflow_dag_runner.KubeflowDagRunner(
        config=runner_config,
        output_dir=OUTPUT_DIR,
        output_filename=output_filename,
    ).run(p)
