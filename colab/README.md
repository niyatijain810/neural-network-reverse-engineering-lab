# Colab Worker Scripts (`colab/`)

These scripts run heavy sweeps (F10 on larger models like `pythia-160m-deduped` or `gpt2`) and small SAE training (F11) on a Google Colab GPU, syncing resumable artifacts (`run.json`, `tensors.safetensors`, `results.parquet`) through Google Drive back into `artifacts/`.

The local web interface never depends on a Colab session being alive. To enable Drive sync detection in the local API, set:

```powershell
$env:COLAB_SYNC_DIR = "G:\My Drive\nn-re-lab\artifacts"
```

## Scripts

- `sweep_circuits.py`: Resumable threshold sweep (`F10`) saving `run.json` and `results.parquet`.
- `train_small_sae.py`: Trains a small ReLU Sparse Autoencoder (`F11`) on residual-stream activations extracted via `TransformerBridge`, reporting **CE loss recovered** and **dead feature rate**.

## Example Usage (in Colab)

```bash
python colab/sweep_circuits.py --model pythia-160m-deduped --output-dir /content/drive/MyDrive/nn-re-lab/artifacts
python colab/train_small_sae.py --model pythia-70m-deduped --layer 0 --d-sae 2048 --steps 200 --output-dir /content/drive/MyDrive/nn-re-lab/artifacts
```
