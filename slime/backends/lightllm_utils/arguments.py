from lightllm.server.api_cli import make_argument_parser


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

    old_add_argument = parser.add_argument

    # Arguments that slime handles directly and should be skipped
    skipped_args = [
        "model_dir",  # mapped from slime's hf_checkpoint
        "trust_remote_code",  # always True in slime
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
        """
        Add arguments to the parser, ensuring that the server arguments are prefixed and skippable.
        """
        # Determine the canonical name for skip check (e.g., "model_dir")
        canonical_name_for_skip_check = None
        if "dest" in kwargs:
            canonical_name_for_skip_check = kwargs["dest"]
        else:
            for flag_name_candidate in name_or_flags:
                if isinstance(flag_name_candidate, str) and flag_name_candidate.startswith("--"):
                    # Derive from first long flag: --foo-bar -> foo_bar
                    stem = flag_name_candidate[2:]
                    canonical_name_for_skip_check = stem.replace("-", "_")
                    break
            # If no long flag and no dest, skip logic might not catch it unless short flags imply a dest.

        if canonical_name_for_skip_check and canonical_name_for_skip_check in skipped_args:
            return  # Skip this entire argument definition

        # If not skipped, proceed to prefix flags and dest
        new_name_or_flags_list = []
        for item_flag in name_or_flags:
            if isinstance(item_flag, str) and item_flag.startswith("-"):
                original_flag_stem = item_flag.lstrip("-")  # "foo-bar" from "--foo-bar", or "f" from "-f"
                prefixed_item = f"--lightllm-{original_flag_stem}"
                new_name_or_flags_list.append(prefixed_item)
            else:
                # Positional arguments or non-string items
                new_name_or_flags_list.append(item_flag)

        # Prepare kwargs for the actual add_argument call.
        # Make a copy to avoid modifying the original kwargs dict.
        final_kwargs = kwargs.copy()

        # If 'dest' is explicitly provided and is a string, prefix it.
        # This ensures the attribute on the args namespace becomes, e.g., args.lightllm_dest_name.
        if "dest" in final_kwargs and isinstance(final_kwargs["dest"], str):
            original_dest = final_kwargs["dest"]
            # Avoid double prefixing if dest somehow already starts with lightllm_
            if not original_dest.startswith("lightllm_"):
                final_kwargs["dest"] = f"lightllm_{original_dest}"
        # If 'dest' is not explicitly provided (or is None/not a string),
        # argparse will derive 'dest' from the (now prefixed) flag names.
        # E.g., if the first flag is "--lightllm-foo-bar", argparse sets dest to "lightllm_foo_bar".

        old_add_argument(*new_name_or_flags_list, **final_kwargs)

    # Create a temporary parser to get lightllm's arguments
    lightllm_parser = make_argument_parser()

    # Temporarily replace add_argument with our wrapper
    parser.add_argument = new_add_argument_wrapper

    # Re-add all arguments from lightllm parser with our wrapper
    for action in lightllm_parser._actions:
        if action.dest == "help":
            continue

        # Get the option strings (flags)
        option_strings = action.option_strings
        if not option_strings:
            continue

        # Prepare kwargs for add_argument
        add_arg_kwargs = {}
        if action.type is not None:
            add_arg_kwargs["type"] = action.type
        if action.default is not None and action.default != "==SUPPRESS==":
            add_arg_kwargs["default"] = action.default
        if action.help:
            add_arg_kwargs["help"] = action.help
        if action.nargs is not None:
            add_arg_kwargs["nargs"] = action.nargs
        if action.choices is not None:
            add_arg_kwargs["choices"] = action.choices
        if action.const is not None:
            add_arg_kwargs["const"] = action.const
        if action.dest:
            add_arg_kwargs["dest"] = action.dest

        # Handle store_true/store_false actions
        if hasattr(action, "const"):
            if action.default is False and action.const is True:
                add_arg_kwargs["action"] = "store_true"
            elif action.default is True and action.const is False:
                add_arg_kwargs["action"] = "store_false"

        try:
            parser.add_argument(*option_strings, **add_arg_kwargs)
        except Exception:
            # Skip if argument addition fails (e.g., conflicting args)
            pass

    # Restore original add_argument
    parser.add_argument = old_add_argument

    return parser


def validate_args(args):
    """
    Validate and set lightllm-specific arguments.
    """
    # Map slime's tensor parallel size to lightllm's tp
    args.lightllm_tp = args.rollout_num_gpus_per_engine

    # If data parallel is needed (for models like deepseekv2)
    if hasattr(args, "lightllm_dp") and args.lightllm_dp > 1:
        # For deepseekv2, dp should equal tp
        pass

    return args
