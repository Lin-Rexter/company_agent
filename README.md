## 環境安裝

本專案依賴本機的 `hermes-agent`，請先確認已完成官方安裝（預設路徑為 `~/.hermes/hermes-agent`）。

1. 安裝專案依賴：

   ```bash
   uv sync
   ```

2. 將本機的 `hermes-agent` 掛載進虛擬環境：

   ```bash
   uv pip install -e "\$HOME/.hermes/hermes-agent"
   ```

   _(若你的 `hermes-agent` 安裝在其他位置，請替換成實際路徑；若需要完整依賴請加上 `[all]`。)_

3. 啟動專案：
   ```bash
   uv run <你的啟動指令>
   ```
