# Qwen3-Reranker model extension.

# Host-only: configuration, probe, prompt template and tokenization. No HIP, so diagnostics, probes
# and the prompt tests work on machines without a GPU.
gufo_extension_target(
  NAME gufo_qwen3_reranker
  SOURCES
    src/config.cpp
    src/probe.cpp
    src/prompt.cpp
    src/extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    gufo::qwen_family
)
if(TARGET gufo_qwen3_reranker)
  target_include_directories(gufo_qwen3_reranker PUBLIC ${GUFO_EXTENSION_BUILD_ROOT}/src)
endif()

# The engine, runner and provider registration.
gufo_extension_target(
  NAME gufo_qwen3_reranker_hip
  SOURCES
    src/engine.cpp
    src/runner.cpp
    src/provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_reranker
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
)
if(TARGET gufo_qwen3_reranker_hip)
  gufo_extension_hip_sources(gufo_qwen3_reranker_hip SOURCES src/hip/kernels.hip)
endif()

# Tests (built only with BUILD_TESTING=ON; the GPU one also needs HIP).
gufo_extension_target(
  NAME qwen3_reranker_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker gufo_ext_runtime gufo_ext_core
)
gufo_extension_target(
  NAME qwen3_reranker_prompt_test
  SOURCES tests/prompt_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker gufo_ext_runtime gufo_ext_core gufo::qwen_family
)
gufo_extension_target(
  NAME qwen3_reranker_engine_test
  SOURCES tests/engine_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_hip gufo_qwen3_reranker gufo_ext_runtime gufo_ext_core gufo_ext_hip
)

if(TARGET qwen3_reranker_probe_test)
  add_test(NAME qwen3_reranker.probe COMMAND qwen3_reranker_probe_test)
endif()
if(TARGET qwen3_reranker_prompt_test)
  add_test(NAME qwen3_reranker.prompt COMMAND qwen3_reranker_prompt_test)
  set_tests_properties(qwen3_reranker.prompt PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(TARGET qwen3_reranker_engine_test)
  add_test(NAME qwen3_reranker.engine COMMAND qwen3_reranker_engine_test)
  set_tests_properties(qwen3_reranker.engine PROPERTIES SKIP_RETURN_CODE 77)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY.md"
  DESTINATION share/licenses/gufo/extensions/qwen3_reranker)
