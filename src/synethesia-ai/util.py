import numpy as np, matplotlib.pyplot as plt
import preprocess

S = np.load("data/preprocessed/10.npy").astype(np.float32)            # (64, frames)
t = np.arange(S.shape[1]) / preprocess.FPS                              # seconds
plt.figure(figsize=(12, 4))
plt.imshow(S, origin="lower", aspect="auto", cmap="magma", extent=[0, t[-1], 0, preprocess.N_MELS])
plt.colorbar(label="dB"); plt.xlabel("Time (s)"); plt.ylabel("Mel band"); plt.show()