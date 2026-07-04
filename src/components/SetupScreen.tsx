interface SetupStatus {
  whisper_model: boolean;
  llama_model: boolean;
  llama_binary: boolean;
  embedding_model: boolean;
  data_dir: string;
  whisper_model_path: string;
  llama_model_path: string;
  llama_binary_path: string;
  embedding_model_path: string;
  sherpa_binary: boolean;
  diarization_segmentation_model: boolean;
  diarization_embedding_model: boolean;
  sherpa_binary_path: string;
  diarization_segmentation_model_path: string;
  diarization_embedding_model_path: string;
}

interface Props {
  status: SetupStatus;
  onRefresh: () => void;
}

const WHISPER_URL =
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin";
const LLAMA_MODEL_URL =
  "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf";
const EMBEDDING_MODEL_URL =
  "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf";
const SHERPA_BINARY_URL =
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.13.3/sherpa-onnx-v1.13.3-osx-arm64-shared.tar.bz2";
const SHERPA_SEGMENTATION_MODEL_URL =
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2";
const SHERPA_EMBEDDING_MODEL_URL =
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx";

export default function SetupScreen({ status, onRefresh }: Props) {
  const steps = [
    {
      label: "Whisper large-v3 model (~3 GB)",
      done: status.whisper_model,
      url: WHISPER_URL,
      dest: status.whisper_model_path,
      note: "Speech recognition. Download and move to the path shown.",
    },
    {
      label: "Qwen2.5-7B LLM model (~4.5 GB)",
      done: status.llama_model,
      url: LLAMA_MODEL_URL,
      dest: status.llama_model_path,
      note: "Text cleanup. Download and move to the path shown.",
    },
    {
      label: "llama-completion + llama-embedding binaries",
      done: status.llama_binary,
      url: null,
      dest: status.llama_binary_path,
      note: "Already built at ~/Desktop/llama.cpp-build/build/bin/ — copy both llama-completion and llama-embedding (and their libllama-*-impl.dylib companions) into the bin/ folder shown.",
    },
    {
      label: "nomic-embed-text-v1.5 embedding model (~84 MB)",
      done: status.embedding_model,
      url: EMBEDDING_MODEL_URL,
      dest: status.embedding_model_path,
      note: "Powers semantic search over saved meetings. Download and move to the path shown.",
    },
    {
      label: "Sherpa-ONNX speaker-diarization binary (~24 MB, optional)",
      done: status.sherpa_binary,
      url: SHERPA_BINARY_URL,
      dest: status.sherpa_binary_path,
      note: "Enables the optional \"Identify Speakers\" feature. Extract the tar.bz2 and copy sherpa-onnx-offline-speaker-diarization and libonnxruntime.1.24.4.dylib into the bin/ folder shown (flat, alongside the other binaries).",
      optional: true,
    },
    {
      label: "Pyannote speaker-segmentation model (~6.8 MB, optional)",
      done: status.diarization_segmentation_model,
      url: SHERPA_SEGMENTATION_MODEL_URL,
      dest: status.diarization_segmentation_model_path,
      note: "Extract and move model.onnx to the path shown.",
      optional: true,
    },
    {
      label: "CAM++ speaker-embedding model (~28 MB, optional)",
      done: status.diarization_embedding_model,
      url: SHERPA_EMBEDDING_MODEL_URL,
      dest: status.diarization_embedding_model_path,
      note: "Download and move to the path shown.",
      optional: true,
    },
  ];

  return (
    <div className="setup-screen">
      <h1>NeemO Setup</h1>
      <p className="setup-desc">
        All processing happens <strong>100% offline</strong> on your Mac — no
        data ever leaves your machine. Download the models once, then everything
        runs locally.
      </p>

      <div className="setup-steps">
        {steps.map((step) => (
          <div key={step.label} className={`setup-step ${step.done ? "done" : ""}`}>
            <div className="step-header">
              <span className="step-icon">{step.done ? "✓" : "○"}</span>
              <span className="step-label">{step.label}</span>
              {step.optional && <span className="step-optional-badge">optional</span>}
            </div>
            <p className="step-note">{step.note}</p>
            <code className="step-dest">{step.dest}</code>
            {!step.done && step.url && (
              <a
                className="step-btn"
                href={step.url}
                target="_blank"
                rel="noreferrer"
              >
                Download ↗
              </a>
            )}
          </div>
        ))}
      </div>

      <div className="setup-footer">
        <p>
          Data directory: <code>{status.data_dir}</code>
        </p>
        <button onClick={onRefresh} className="btn-primary">
          Check Again
        </button>
      </div>
    </div>
  );
}
