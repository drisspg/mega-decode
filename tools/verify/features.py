"""User-visible features and the tests that exercise them: start here from a bug report.

A row lists host tests that exercise each flag or behaviour it names, in the code every family
shares and in each family's own code; a row whose name lists families (inkling, qwen4, glimmer)
covers only theirs, and a comment over a row names any family whose code no CPU test exercises.
The tests need not catch every break of what a row names, so a passing feature run is a quick
check, not proof: anyone who finds a test that fails on a break its row misses adds it to the
row, and a feature that is not listed gets a row once a test that fails when it breaks is found.
A row marked "needs cached tokenizers" fails on its tests' skips without the checkpoints'
tokenizers in the Hugging Face cache.

A listed test fails wherever it skips under verify, and host runs every one of them, so a skip
or a rename shows there. That does not show a row passes alone, as `feature QUERY` runs it: a
test that relies on state another test sets up passes in host and fails alone.
"""

FEATURES: dict[str, tuple[str, ...]] = {
    # --verify-tokens has no row: no CPU test fails when a family's chat ignores the width.
    "inkling --loops": (
        "tests/test_app.py::test_target_only_inkling_disables_drafter_and_can_override_loops",
        "tests/test_inkling_chat.py::test_target_core_loop_override",
        "tests/test_inkling_chat.py::test_target_cache_and_backend_share_loop_schedule",
        "tests/test_app.py::test_invalid_launch_settings_do_not_load",
        "tests/test_inkling_megakernel_schedule.py::test_three_pass_step_routes_previous_states_to_every_gated_visit",
        "tests/test_inkling_megakernel_host.py::test_chat_backend_retires_all_launch_epochs[one-token]",
        "tests/test_inkling_megakernel_host.py::test_speculative_decode_compiles_for_each_requested_device",
    ),
    "inkling --parallel-prefill": (
        "tests/test_app.py::test_inkling_launch_overrides_reach_resident_chat",
        "tests/test_inkling_chat.py::test_speculative_prefill_routes_the_final_block",
        "tests/test_app.py::test_invalid_launch_settings_do_not_load",
        "tests/test_app.py::test_inkling_launches_with_sampled_speculation_and_parallel_prefill",
        "tests/test_inkling_chat.py::test_parallel_prefill_requires_quantized_megakernel_spec",
        "tests/test_inkling_prefill.py::test_incremental_prefill_keeps_the_retry_block",
        "tests/test_inkling_chat.py::test_warm_prefill_warms_parallel_prefill_when_enabled_and_context_permits",
    ),
    "inkling --checkpoint backend choice": (
        "tests/test_app.py::test_local_profiles",
        "tests/test_app.py::test_explicit_inkling_backend_requires_its_checkpoint_files",
        "tests/test_inkling_chat.py::test_checkpoint_download_takes_the_backends_files",
        "tests/test_inkling_chat.py::test_backends_load_the_experts_they_decode",
    ),
    "inkling checkpoint and adapter revision pins": (
        "tests/test_inkling_chat.py::test_checkpoint_download_takes_the_backends_files",
        "tests/test_inkling_chat.py::test_adapter_download_progress",
        "tests/test_inkling_chat.py::test_unpinned_repos_download_their_default_branch",
        "tests/test_docs.py::test_every_pin_names_a_commit",
        "tests/test_docs.py::test_docs_link_the_pi_adapter_inkling_serves",
    ),
    "qwen4 mixed GPU architectures and GDN prefill CUTE_DSL_ARCH": (
        "tests/test_app.py::test_qwen4_gdn_prefill_requires_only_the_selected_gpu_to_match",
        "tests/test_app.py::test_qwen4_cold_decode_targets_the_selected_gpu",
        "tests/test_device_placement.py::test_the_qwen4_runner_allocates_and_launches_on_its_weights_gpu",
        "tests/test_device_placement.py::test_the_qwen4_spec_backend_keeps_its_verifier_and_drafter_on_its_weights_gpu",
    ),
    "serve and pi --batch-size, automatic overlap and FIFO admission": (
        "tests/test_batch_cli.py::test_batch_launch",
        "tests/test_batch_cli.py::test_paired_batch_reuses_the_loaded_draft",
        "tests/test_batch_cli.py::test_auto_respects_post_load_budget_before_allocating",
        "tests/test_batch_cli.py::test_auto_uses_draft_with_resident_grid_and_memory_budget",
        "tests/test_scheduler.py::test_fifth_request_refills_first_finished_slot_while_three_keep_decoding",
        "tests/test_scheduler.py::test_long_admission_yields_to_decode_at_chunk_boundaries",
        "tests/test_scheduler.py::test_auto_handoff_preserves_stream_and_returns_to_solo",
        "tests/test_scheduler.py::test_interrupted_solo_does_not_reuse_abandoned_state_or_close_admission",
        "tests/test_megakernel_serve.py::test_automatic_preserves_echo_across_other_histories",
        "tests/test_megakernel_serve.py::test_automatic_rerenders_ambiguous_replies_without_tool_ids",
        "tests/test_megakernel_serve.py::test_incomplete_body_does_not_start_prefill",
        "tests/test_megakernel_serve.py::test_scheduled_disconnect_during_prefill_does_not_promote_retry",
        "tests/test_megakernel_serve.py::test_automatic_admits_a_slow_prompt_before_a_later_short_one",
        "tests/test_megakernel_serve.py::test_failed_scheduler_ends_stream_and_refuses_later_requests",
    ),
    "serve and pi --sessions and --paged-kv": (
        "tests/test_app.py::test_paged_kv_requires_multiple_sessions",
        "tests/test_megakernel_serve.py::test_auto_sessions_bound_echo_only_histories",
        "tests/test_megakernel_serve.py::test_prefill_oom_frees_parked_storage_for_retry",
        "tests/test_app.py::test_public_commands_use_and_display_loaded_sampling",
        "tests/test_megakernel_serve.py::test_interleaved_histories_restore_echo_and_cache_in_place",
        "tests/test_megakernel_serve.py::test_disconnected_history_keeps_echo_without_a_snapshot",
        "tests/test_megakernel_serve.py::test_session_budget_includes_incoming_snapshot_and_preserves_longest_prefix",
        "tests/test_megakernel_serve.py::test_session_eviction_releases_storage_only_for_an_admitted_replacement",
        "tests/test_megakernel_serve.py::test_family_session_restores_both_caches_after_ring_wrap",
    ),
    "serve on the GPU current at launch": (
        "tests/test_app.py::test_profile_loads_on_the_gpu_it_chose_its_settings_for",
        "tests/test_megakernel_chat.py::test_decode_graph_follows_the_resident_position",
        "tests/test_device_placement.py::test_loading_a_chat_builds_its_model_on_the_gpu_it_is_given",
    ),
    "inkling --show-thinking": (
        "tests/test_app.py::test_inkling_launch_overrides_reach_resident_chat",
        "tests/test_inkling_chat.py::test_terminal_stream_preserves_unmarked_text_and_private_history",
        "tests/test_app.py::test_invalid_launch_settings_do_not_load",
    ),
    "inkling --adapter choice and LoRA merge arithmetic": (
        "tests/test_app.py::test_default_profile",
        "tests/test_app.py::test_inkling_launch_overrides_reach_resident_chat",
        "tests/test_app.py::test_target_only_inkling_disables_drafter_and_can_override_loops",
        "tests/test_inkling_chat.py::test_merge_adapter_onto_resident_projection_weights",
        "tests/test_app.py::test_invalid_launch_settings_do_not_load",
        "tests/test_app.py::test_local_profiles",
        "tests/test_inkling_chat.py::test_adapter_download_progress",
    ),
    "inkling and glimmer --reasoning-effort": (
        "tests/test_app.py::test_inkling_launch_overrides_reach_resident_chat",
        "tests/test_app.py::test_glimmer_local_target_only",
        "tests/test_app.py::test_pi_preserves_named_levels_at_effort_extremes",
        "tests/test_app.py::test_glimmer_pi_named_effort",
        "tests/test_app.py::test_invalid_launch_settings_do_not_load",
        "tests/test_inkling_chat.py::test_reasoning_effort_accepts_levels_and_numbers",
        "tests/test_inkling_chat.py::test_reasoning_effort_rejects_other_values",
        "tests/test_inkling_chat.py::test_launch_effort_reaches_the_chat_models_prompts",
        "tests/test_glimmer_chat.py::test_launch_options_reach_the_chat_model",
        "tests/test_glimmer_serve.py::test_request_effort_or_launch_default_reaches_the_prompt",
        "tests/test_app.py::test_default_profile",
        "tests/test_app.py::test_glimmer_launch",
    ),
    "glimmer launch defaults, --backend, --max-len": (
        "tests/test_app.py::test_glimmer_launch",
        "tests/test_app.py::test_glimmer_local_target_only",
        "tests/test_app.py::test_inkling_launch_overrides_reach_resident_chat",
        "tests/test_app.py::test_invalid_launch_settings_do_not_load",
        "tests/test_glimmer_chat.py::test_launch_options_reach_the_chat_model",
        "tests/test_app.py::test_pi_serves_only_its_own_endpoint",
    ),
    "qwen4 --draft-vocab": (
        "tests/test_app.py::test_bad_draft_ids_are_cli_errors_before_any_hub_access",
        "tests/test_app.py::test_qwen4_generate_selects_profile",
        "tests/test_app.py::test_qwen4_draft_vocab_reaches_the_mtp_drafter",
        "tests/test_app.py::test_shortlist_must_fit_local_checkpoint_vocab",
        "tests/test_qwen4_chat.py::test_mtp_drafter_scores_and_samples_only_its_draft_vocabulary",
    ),
    "glimmer --precision and --checkpoint quantization": (
        "tests/test_app.py::test_glimmer_nvfp4_reaches_every_command",
        "tests/test_app.py::test_glimmer_loads_a_local_modelopt_checkpoint",
        "tests/test_app.py::test_glimmer_rejects_unsupported_quantization_before_loading",
        "tests/test_app.py::test_invalid_launch_settings_do_not_load",
        "tests/test_app.py::test_cli_rejects_before_downloading_weights",
        "tests/test_app.py::test_real_serves_each_model_it_offers",
        "tests/test_glimmer_chat.py::test_profile_loads_the_pinned_target_on_the_current_gpu",
        "tests/test_glimmer_modelopt.py::test_config_selects_modelopt_projections",
    ),
    "qwen4 --precision": (
        "tests/test_app.py::test_qwen4_precision_selects_pinned_checkpoint",
        "tests/test_app.py::test_qwen4_precision_reaches_every_command",
    ),
    "generate and chat --max-tokens": (
        "tests/test_app.py::test_qwen4_generate_selects_profile",
        "tests/test_app.py::test_chat_keeps_one_conversation_and_recovers_when_full",
        "tests/test_megakernel_chat.py::test_callback_can_switch_streams_between_token_readbacks",
        "tests/test_app.py::test_command_defaults_and_bounds",
        "tests/test_megakernel_spec.py::test_a_reply_is_capped_by_the_request_or_by_the_room_left",
    ),
    "chat (inkling, qwen4) terminal stream, multi-turn history and full-context restart": (
        "tests/test_app.py::test_chat_keeps_one_conversation_and_recovers_when_full",
        "tests/test_inkling_chat.py::test_terminal_stream_preserves_unmarked_text_and_private_history",
        "tests/test_qwen4_chat.py::test_terminal_streams_raw_tags_and_split_utf8_without_redecoding_the_reply",
        "tests/test_qwen4_chat.py::test_reply_history_separates_reasoning_from_the_answer",
        "tests/test_inkling_chat.py::test_prompt_renders_every_turn",
        "tests/test_qwen4_chat.py::test_prompt_renders_every_turn",
    ),
    # Emptying any family's stop-token set fails no CPU test.
    "chat stop token in the shared decode loop": (
        "tests/test_inkling_chat.py::test_server_stream_and_prompt_reuse[None]",
    ),
    "pi --no-tools": ("tests/test_app.py::test_pi_serves_only_its_own_endpoint",),
    "pi PROMPT print mode": ("tests/test_app.py::test_pi_serves_only_its_own_endpoint",),
    "serve --port": (
        "tests/test_app.py::test_serve_listens_on_the_port_it_reports",
        "tests/test_app.py::test_command_defaults_and_bounds",
    ),
    # Inkling's megakernel drafter hands its kernel's mask states to the sampled head only on
    # the GPU: test_inkling_draft_kernel.py::test_sample_conditions_next_draft_on_draw.
    "sampling --temperature --top-k --top-p": (
        "tests/test_app.py::test_public_commands_use_and_display_loaded_sampling",
        "tests/test_app.py::test_inkling_launch_overrides_reach_resident_chat",
        "tests/test_app.py::test_inkling_launches_with_sampled_speculation_and_parallel_prefill",
        "tests/test_app.py::test_glimmer_local_target_only",
        "tests/test_app.py::test_qwen4_launch_overrides_reach_resident_chat",
        "tests/test_inkling_chat.py::test_server_uses_profile_sampling_for_requests",
        "tests/test_inkling_chat.py::test_speculative_decode_hands_the_policy_to_its_step",
        "tests/test_megakernel_chat.py::test_positive_temperature_draws_from_the_policys_distribution",
        "tests/test_megakernel_sampling.py::test_filtered_selection_matches_full_sort",
        "tests/test_megakernel_sampling.py::test_tiled_draw_weights_tiles_by_mass_not_population",
        "tests/test_glimmer_dflash.py::test_chunked_prefill_and_proposals_match_hf_generator",
        "tests/test_qwen4_chat.py::test_mtp_drafter_scores_and_samples_only_its_draft_vocabulary",
        "tests/test_qwen4_spec.py::test_torch_mtp_conditionals_follow_the_sampled_tokens",
        "tests/test_inkling_megakernel_host.py::test_drafter_conditionals_follow_the_sampled_tokens",
        "tests/test_megakernel_spec.py::test_rejection_sampling_preserves_target_distribution",
        "tests/test_megakernel_spec.py::test_two_conditional_drafts_and_bonus_have_the_correct_joint_mass",
        "tests/test_megakernel_spec.py::test_chat_samples_replies_from_the_policys_distribution",
        "tests/test_megakernel_chat.py::test_invalid_sampling_fails_before_work",
        "tests/test_app.py::test_cli_rejects_before_downloading_weights",
        "tests/test_qwen4_chat.py::test_hf_generation_defaults_for_local_checkpoint_file",
        "tests/test_app.py::test_qwen4_precision_selects_pinned_checkpoint",
        "tests/test_app.py::test_chat_keeps_one_conversation_and_recovers_when_full",
        "tests/test_qwen4_chat.py::test_dev_cli_uses_resolved_sampling_for_each_turn",
        "tests/test_glimmer_chat.py::test_launch_options_reach_the_chat_model",
        "tests/test_megakernel_spec.py::test_a_policy_differing_in_one_option_gets_its_own_decoder",
        "tests/test_megakernel_sampling.py::test_nucleus_crosses_exact_mass_inside_a_tie_flood",
        "tests/test_megakernel_sampling.py::test_top_k_cannot_turn_an_invalid_logit_row_into_zero_mass",
        "tests/test_megakernel_sampling.py::test_extreme_temperature_keeps_impossible_tokens_impossible",
        "tests/test_megakernel_spec.py::test_sampling_needs_a_drafter_that_samples",
        "tests/test_megakernel_sampling.py::test_probabilities_filter_only_when_asked",
        "tests/test_megakernel_sampling.py::test_nucleus_stops_at_the_token_whose_mass_reaches_p_exactly",
        "tests/test_megakernel_sampling.py::test_tiny_temperature_keeps_only_the_best_token",
        "tests/test_qwen4_chat.py::test_malformed_generation_config_is_not_a_greedy_fallback",
        "tests/test_qwen4_chat.py::test_cli_rejects_qwen4_options_before_loading",
        "tests/test_megakernel_spec.py::test_prepare_builds_the_policys_decoder_without_advancing_the_seed",
    ),
    "serve streaming /v1/chat/completions, max_tokens, developer role and usage": (
        "tests/test_megakernel_serve.py::test_streamed_tool_call_and_next_prefill[echo]",
        "tests/test_megakernel_serve.py::test_qwen_literal_tag_prefix_at_end_of_stream",
        "tests/test_megakernel_serve.py::test_a_requested_token_limit_cuts_the_reply",
        "tests/test_inkling_chat.py::test_server_prompts_with_the_requests_tools_and_streams_the_reply_as_written",
        "tests/test_glimmer_serve.py::test_server_prompts_with_and_streams_calls_to_the_requests_tools",
        "tests/test_megakernel_chat.py::test_callback_can_switch_streams_between_token_readbacks",
        "tests/test_inkling_chat.py::test_server_stream_and_prompt_reuse[None]",
        "tests/test_qwen4_serve.py::test_text_streams_immediately_but_an_open_call_waits_for_its_end",
        "tests/test_qwen4_serve.py::test_streamed_reply_is_the_same_at_every_chunk_boundary[own-think-tag]",
        "tests/test_glimmer_serve.py::test_text_streams_immediately_and_only_control_ids_switch_recipients",
        "tests/test_glimmer_serve.py::test_streamed_recipients_and_calls_at_different_chunk_boundaries",
        "tests/test_megakernel_serve.py::test_a_context_without_room_for_a_token_is_rejected_before_streaming",
        "tests/test_megakernel_serve.py::test_a_token_limit_that_is_not_a_positive_integer_gets_400_before_streaming",
    ),
    "serve streaming end-of-reply flush (needs cached tokenizers)": (
        "tests/test_qwen4_serve.py::test_only_special_token_ids_delimit_a_streamed_reply",
        "tests/test_qwen4_serve.py::test_streamed_utf8_is_append_only_through_a_control_token_and_eof",
        "tests/test_glimmer_serve.py::test_cut_or_mismatched_invocation_is_text_not_an_action",
        "tests/test_glimmer_serve.py::test_text_streams_immediately_and_only_control_ids_switch_recipients",
        "tests/test_inkling_chat.py::test_server_prompts_with_the_requests_tools_and_streams_the_reply_as_written",
        "tests/test_inkling_chat.py::test_a_reply_cut_inside_a_character_ends_with_its_u_fffd",
    ),
    "serve tool calls (needs cached tokenizers)": (
        "tests/test_megakernel_serve.py::test_streamed_tool_call_and_next_prefill[echo]",
        "tests/test_inkling_chat.py::test_http_keeps_reasoning_and_structured_tool_calls",
        "tests/test_qwen4_serve.py::test_streamed_reply_is_the_same_at_every_chunk_boundary",
        "tests/test_qwen4_serve.py::test_call_arrives_once_whole",
        "tests/test_megakernel_serve.py::test_a_parameter_schema_that_is_not_an_object_leaves_its_value_text",
        "tests/test_glimmer_serve.py::test_streamed_recipients_and_calls_at_different_chunk_boundaries",
        "tests/test_glimmer_serve.py::test_cut_or_mismatched_invocation_is_text_not_an_action",
        "tests/test_glimmer_serve.py::test_undeclared_tool_is_text",
        "tests/test_glimmer_serve.py::test_server_prompts_with_and_streams_calls_to_the_requests_tools",
        "tests/test_inkling_chat.py::test_server_prompts_with_the_requests_tools_and_streams_the_reply_as_written",
        "tests/test_qwen4_serve.py::test_tool_loop_turn_keeps_generated_tokens_and_round_trips",
        "tests/test_qwen4_serve.py::test_prompt_states_tools_and_reasoning_effort",
        "tests/test_megakernel_serve.py::test_echoed_reasoning_and_call_arguments_reach_the_template",
        "tests/test_glimmer_serve.py::test_request_tools_and_echoed_reasoning_reach_the_prompt",
        "tests/test_glimmer_serve.py::test_a_complete_call_keeps_an_invalid_typed_value_as_written",
        "tests/test_glimmer_serve.py::test_text_streams_immediately_and_only_control_ids_switch_recipients",
    ),
    "serve reasoning_content (needs cached tokenizers)": (
        "tests/test_megakernel_serve.py::test_streamed_tool_call_and_next_prefill[echo]",
        "tests/test_megakernel_serve.py::test_echoed_reasoning_content_reuses_the_generated_reply",
        "tests/test_inkling_chat.py::test_http_keeps_reasoning_and_structured_tool_calls",
        "tests/test_qwen4_serve.py::test_text_streams_immediately_but_an_open_call_waits_for_its_end",
        "tests/test_glimmer_serve.py::test_text_streams_immediately_and_only_control_ids_switch_recipients",
        "tests/test_glimmer_serve.py::test_server_prompts_with_and_streams_calls_to_the_requests_tools",
        "tests/test_inkling_chat.py::test_server_prompts_with_the_requests_tools_and_streams_the_reply_as_written",
        "tests/test_qwen4_serve.py::test_streamed_reply_is_the_same_at_every_chunk_boundary",
        "tests/test_glimmer_serve.py::test_streamed_recipients_and_calls_at_different_chunk_boundaries",
        "tests/test_qwen4_serve.py::test_prompt_states_tools_and_reasoning_effort",
        "tests/test_glimmer_serve.py::test_loopback_tool_result_reuses_only_unchanged_generated_history",
        "tests/test_megakernel_serve.py::test_echoed_reasoning_and_call_arguments_reach_the_template",
        "tests/test_glimmer_serve.py::test_request_tools_and_echoed_reasoning_reach_the_prompt",
        "tests/test_qwen4_serve.py::test_tool_loop_turn_keeps_generated_tokens_and_round_trips",
    ),
    "serve request reasoning_effort (needs cached tokenizers)": (
        "tests/test_inkling_chat.py::test_server_rejects_invalid_effort_before_generating",
        "tests/test_inkling_chat.py::test_server_renders_requested_effort_or_launch_default",
        "tests/test_qwen4_serve.py::test_prompt_states_tools_and_reasoning_effort",
        "tests/test_glimmer_serve.py::test_no_tools_prompt",
        "tests/test_glimmer_serve.py::test_invalid_request_rejected_before_prefill",
        "tests/test_glimmer_serve.py::test_request_effort_or_launch_default_reaches_the_prompt",
        "tests/test_inkling_chat.py::test_reasoning_effort_accepts_levels_and_numbers",
        "tests/test_inkling_chat.py::test_reasoning_effort_rejects_other_values",
        "tests/test_app.py::test_inkling_launch_overrides_reach_resident_chat",
        "tests/test_glimmer_chat.py::test_launch_options_reach_the_chat_model",
        "tests/test_inkling_chat.py::test_launch_effort_reaches_the_chat_models_prompts",
        "tests/test_qwen4_chat.py::test_terminal_streams_raw_tags_and_split_utf8_without_redecoding_the_reply",
        "tests/test_inkling_chat.py::test_request_reasoning_effort_rejects_other_values",
    ),
    # Inkling's own rendering of the remembered reply is untested: Inkling's server test
    # replaces it.
    "serve cached prefix reuse (qwen4, glimmer; needs cached tokenizers)": (
        "tests/test_megakernel_serve.py::test_streamed_tool_call_and_next_prefill[echo]",
        "tests/test_megakernel_serve.py::test_echoed_reasoning_content_reuses_the_generated_reply",
        "tests/test_qwen4_serve.py::test_tool_loop_turn_keeps_generated_tokens_and_round_trips",
        "tests/test_glimmer_serve.py::test_loopback_tool_result_reuses_only_unchanged_generated_history",
        "tests/test_glimmer_serve.py::test_chat_history_round_trip",
        "tests/test_glimmer_serve.py::test_checkpoint_atem_round_trip_preserves_multiline_strings_and_nested_values",
        "tests/test_megakernel_serve.py::test_rendered_reply_without_stop_finishes_and_rerenders_the_next_turn",
        "tests/test_megakernel_chat.py::test_failed_incremental_prefill_invalidates_prefix",
        "tests/test_megakernel_chat.py::test_failed_callback_rebuilds_rolling_cache",
        "tests/test_inkling_chat.py::test_server_stream_and_prompt_reuse[None]",
        "tests/test_glimmer_ref.py::test_eager_chunks_and_decode_match_transformers[cpu]",
        "tests/test_glimmer_dflash.py::test_chunked_prefill_and_proposals_match_hf_generator[2]",
    ),
    "serve edited history": (
        "tests/test_megakernel_serve.py::test_streamed_tool_call_and_next_prefill[edited-history]",
        "tests/test_inkling_chat.py::test_prompt_renders_every_turn",
        "tests/test_megakernel_serve.py::test_echoed_reasoning_and_call_arguments_reach_the_template",
        "tests/test_glimmer_serve.py::test_request_tools_and_echoed_reasoning_reach_the_prompt",
        "tests/test_inkling_chat.py::test_server_prompts_with_the_requests_tools_and_streams_the_reply_as_written",
    ),
    "serve disconnect recovery (needs cached tokenizers)": (
        "tests/test_inkling_chat.py::test_server_stream_and_prompt_reuse[prefill]",
        "tests/test_inkling_chat.py::test_server_stream_and_prompt_reuse[decode]",
        "tests/test_inkling_chat.py::test_server_stream_and_prompt_reuse[done]",
        "tests/test_megakernel_serve.py::test_qwen_disconnect_rebuilds_state_and_keeps_last_complete_echo",
        "tests/test_megakernel_serve.py::test_disconnect_mid_reply_stops_decoding",
        "tests/test_glimmer_serve.py::test_disconnect_replays_the_final_prefill_chunk",
        "tests/test_megakernel_chat.py::test_callback_can_switch_streams_between_token_readbacks",
        "tests/test_inkling_prefill.py::test_incremental_prefill_keeps_the_retry_block",
        "tests/test_inkling_chat.py::test_secondary_prefill_uses_weight_device",
    ),
    "serve malformed request or full context 400 (needs cached tokenizers)": (
        "tests/test_megakernel_serve.py::test_malformed_request_gets_400_before_streaming",
        "tests/test_megakernel_serve.py::test_full_context_is_rejected_before_streaming",
        "tests/test_glimmer_serve.py::test_invalid_request_rejected_before_prefill",
        "tests/test_qwen4_serve.py::test_template_rejection_returns_400_before_generation",
        "tests/test_inkling_chat.py::test_server_rejects_invalid_effort_before_generating",
        "tests/test_megakernel_serve.py::test_a_context_without_room_for_a_token_is_rejected_before_streaming",
        "tests/test_inkling_chat.py::test_request_reasoning_effort_rejects_other_values",
        "tests/test_megakernel_serve.py::test_a_tool_whose_parameters_are_not_an_object_gets_400_before_streaming",
    ),
}


def names(test: str, nodeid: str) -> bool:
    """Whether a row's ``test`` names pytest's ``nodeid``: the test itself or one of its
    parameters."""
    return nodeid == test or nodeid.startswith(f"{test}[")


def listed(nodeid: str) -> bool:
    """Whether a row runs pytest's ``nodeid``: a test it names, or the module or class holding
    one."""
    return any(
        names(test, nodeid) or test.startswith(f"{nodeid}::")
        for tests in FEATURES.values()
        for test in tests
    )
