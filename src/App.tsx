import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import SetupScreen from "./components/SetupScreen";
import MainScreen from "./components/MainScreen";
import "./App.css";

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

export default function App() {
  const [setup, setSetup] = useState<SetupStatus | null>(null);

  const refresh = async () => {
    const s = await invoke<SetupStatus>("check_setup");
    setSetup(s);
  };

  useEffect(() => { refresh(); }, []);

  if (!setup) return <div className="loading">Loading…</div>;

  const ready = setup.whisper_model && setup.llama_model && setup.llama_binary && setup.embedding_model;

  return ready ? (
    <MainScreen />
  ) : (
    <SetupScreen status={setup} onRefresh={refresh} />
  );
}
