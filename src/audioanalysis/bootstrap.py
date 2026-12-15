"""Connect concrete adapters once at an invocation boundary."""

from audioanalysis.core.ports import (
    AudioServices,
    ProcessServices,
    PromptServices,
    Services,
    StorageServices,
    TextServices,
)


def build_services() -> Services:
    import audioanalysis.adapters.asr.transcription as adapters_asr_transcription
    import audioanalysis.adapters.asr.whisper_cpp as adapters_asr_whisper_cpp
    import audioanalysis.adapters.llm.completion as adapters_llm_completion
    import audioanalysis.adapters.llm.routing as adapters_llm_routing
    import audioanalysis.adapters.storage.analysis as adapters_storage_analysis
    import audioanalysis.adapters.storage.catalog as adapters_storage_catalog
    import audioanalysis.adapters.storage.context as adapters_storage_context
    import audioanalysis.adapters.storage.delivery as adapters_storage_delivery
    import audioanalysis.adapters.storage.identity as adapters_storage_identity
    import audioanalysis.adapters.storage.layout as adapters_storage_layout
    import audioanalysis.adapters.storage.metadata as adapters_storage_metadata
    import audioanalysis.adapters.storage.preprocessing as adapters_storage_preprocessing
    import audioanalysis.adapters.storage.requirements as adapters_storage_requirements
    import audioanalysis.adapters.storage.review as adapters_storage_review
    import audioanalysis.adapters.storage.tags as adapters_storage_tags
    import audioanalysis.adapters.storage.transcripts as adapters_storage_transcripts
    import audioanalysis.config.analysis as config_analysis
    import audioanalysis.config.contexts as config_contexts
    import audioanalysis.config.reports as config_reports
    import audioanalysis.config.requirements as config_requirements
    import audioanalysis.config.tagging as config_tagging
    import audioanalysis.config.taxonomy as config_taxonomy
    import audioanalysis.infrastructure.ffmpeg as infrastructure_ffmpeg
    import audioanalysis.infrastructure.http as infrastructure_http
    import audioanalysis.infrastructure.inputs as infrastructure_inputs
    import audioanalysis.infrastructure.processes as infrastructure_processes
    import audioanalysis.infrastructure.state as infrastructure_state
    from audioanalysis.adapters.storage.folders import save_folder_classification

    return Services(
        audio=AudioServices(
            configure_ffmpeg=infrastructure_ffmpeg.configure_ffmpeg,
            resolve_whisper_cli=adapters_asr_whisper_cpp.resolve_whisper_cli,
            resolve_whisper_model=adapters_asr_whisper_cpp.resolve_whisper_model,
            save_transcription=adapters_storage_transcripts.save_transcription,
            transcribe_audio=adapters_asr_transcription.transcribe_audio,
        ),
        processes=ProcessServices(
            process_tree=infrastructure_processes.ProcessTree,
            identity=infrastructure_processes.identity,
        ),
        prompts=PromptServices(
            load_analysis_template=config_analysis.load_analysis_template,
            load_requirements_template=config_requirements.load_requirements_template,
            load_folder_template=config_taxonomy.load_folder_template,
            enabled_report_prompts=config_reports.enabled_report_prompts,
            load_context_config=config_contexts.load_context_config,
            load_report_prompts=config_reports.load_report_prompts,
            load_tagging_config=config_tagging.load_tagging_config,
            load_folder_taxonomy_config=config_taxonomy.load_folder_taxonomy_config,
            load_requirements_config=config_requirements.load_requirements_config,
        ),
        storage=StorageServices(
            save_folder_classification=save_folder_classification,
            ensure_directory=infrastructure_state.ensure_directory,
            write_text=infrastructure_state.write_text,
            read_json=adapters_storage_tags.read_json,
            apply_tags_to_meta=adapters_storage_tags.apply_tags_to_meta,
            create_transcript_id=adapters_storage_identity.create_transcript_id,
            parse_recording_timestamp=adapters_storage_metadata.parse_recording_timestamp,
            save_context_classification=adapters_storage_context.save_context_classification,
            save_preprocessed_transcript=adapters_storage_preprocessing.save_preprocessed_transcript,
            save_report=adapters_storage_analysis.save_report,
            save_requirements_report=adapters_storage_requirements.save_requirements_report,
            save_tags=adapters_storage_tags.save_tags,
            save_topic_classification_report=adapters_storage_requirements.save_topic_classification_report,
            write_correction_review=adapters_storage_review.write_correction_review,
            audio_extensions=frozenset(infrastructure_inputs.AUDIO_EXTENSIONS),
            file_lock=infrastructure_state.FileLock,
            layout=adapters_storage_layout.RunOutputLayout,
            build_delivery_zip=adapters_storage_delivery.build_delivery_zip,
            build_index=adapters_storage_catalog.build_index,
            build_recording_zip=adapters_storage_delivery.build_recording_zip,
            cleaned_transcript_path_for=adapters_storage_layout.cleaned_transcript_path_for,
            discover_inputs=infrastructure_inputs.discover_inputs,
            write_json=infrastructure_state.write_json,
        ),
        text=TextServices(
            create_router=adapters_llm_routing.ProfileModelRouter,
            complete_text=adapters_llm_completion.complete_text,
            complete_json=adapters_llm_completion.complete_json,
            create_response=infrastructure_http.create_response,
        ),
    )
