from lightllm.server.api_cli import add_cli_args


# TODO: use all lightllm router arguments with `--lightllm-router` prefix
def add_lightllm_router_arguments(parser):
    """
    Add arguments to the parser for the LightLLM router.
    For compatibility, we reuse sglang_router infrastructure.
    """
    # Router arguments are already added by sglang, we just reuse them
    # The lightllm backend will use the same sglang_router infrastructure
    return parser


def add_lightllm_arguments(parser):
    """
    Add arguments to the parser for the LightLLM server.
    """
    parser = add_lightllm_router_arguments(parser)
    parser.add_argument("--lightllm-server-concurrency", type=int, default=512)
    old_add_argument = parser.add_argument

    # Arguments that slime handles directly and should be skipped
    skipped_args = [
        "model_dir",
        "data_type",
        "trust_remote_code",
        # memory
        "enable_torch_memory_saver",
        # distributed
        "tp",
        "port",
        "host",
        "nnodes",
        "node_rank",
        "nccl_port",
        "nccl_host",
    ]

    def new_add_argument_wrapper(*name_or_flags, **kwargs):
        # Assuming all lightllm's starup args keep the form of "--xx_xx"
        args_name = name_or_flags[0][2:]

        if args_name in skipped_args:
            return

        new_name_or_flags_list = []
        for item_flag in name_or_flags:
            if isinstance(item_flag, str) and item_flag.startswith("-"):
                original_flag_stem = item_flag.lstrip("-")
                prefixed_item = f"--lightllm-{original_flag_stem}"
                new_name_or_flags_list.append(prefixed_item)
            else:
                new_name_or_flags_list.append(item_flag)

        final_kwargs = kwargs.copy()
        old_add_argument(*new_name_or_flags_list, **final_kwargs)

    # Temporarily replace add_argument with our wrapper
    parser.add_argument = new_add_argument_wrapper

    # Add all lightllm arguments with our wrapper
    add_cli_args(parser)

    # Restore original add_argument
    parser.add_argument = old_add_argument

    return parser


def validate_args(args):
    # TODO

    args.lightllm_tp = args.rollout_num_gpus_per_engine

    return args
