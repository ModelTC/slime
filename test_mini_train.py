import time

import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager
from slime.utils.arguments import parse_args
from slime.utils.logging_utils import configure_logger
from slime.utils.tracking_utils import init_tracking


def test_mini_train(args):
    configure_logger()
    print("Logger configured successfully")

    # allocate the GPUs
    pgs = create_placement_groups(args)
    print("Placement groups created successfully")

    init_tracking(args)
    print("Tracking initialized successfully")

    # create the rollout manager, with lightllm engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    args.offload_rollout = False
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])
    print(f"Rollout manager created successfully, num_rollout_per_epoch: {num_rollout_per_epoch}")

    # Test rollout generation
    print("Starting rollout generation test...")
    rollout_id = 0
    start_time = time.time()

    try:
        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))
        end_time = time.time()

        print(f"Rollout generation completed successfully in {end_time - start_time:.2f} seconds")
        print(f"Rollout data type: {type(rollout_data_ref)}")

        # Try to access some basic info about the rollout data
        if hasattr(rollout_data_ref, "__len__"):
            print(f"Rollout data length: {len(rollout_data_ref)}")

        # Print a small sample of the data if possible
        if hasattr(rollout_data_ref, "__getitem__") and len(rollout_data_ref) > 0:
            sample = rollout_data_ref[0]
            print(f"Sample type: {type(sample)}")
            if hasattr(sample, "__dict__"):
                print(f"Sample attributes: {list(sample.__dict__.keys())}")

        print("Test completed successfully!")

    except Exception as e:
        print(f"Error during rollout generation: {e}")
        import traceback

        traceback.print_exc()

    # Clean up
    ray.get(rollout_manager.dispose.remote())
    print("Rollout manager disposed successfully")


if __name__ == "__main__":
    args = parse_args()
    test_mini_train(args)
