# 環境與依賴清單

此目錄集中既有訓練環境檔，僅調整位置，沒有升級套件。

| 檔案 | 適用環境 |
| --- | --- |
| `environment.yml`、`requirements.lock.txt` | 先前 Windows／Conda 環境快照 |
| `requirements-linux.txt`、`requirements-linux.lock.txt` | Linux 訓練環境需求與鎖檔 |
| `requirements-colab.txt`、`requirements-colab.lock.txt` | Colab profile 需求與鎖檔 |

不是每份都要安裝。依目標主機選一組，先核對 Python／CUDA 版本；本機 compute CLI 僅用標準函式庫，不需要這套模型訓練依賴。Linux／Colab 安裝入口仍是 `scripts/setup_linux.sh`。
