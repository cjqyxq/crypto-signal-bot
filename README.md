# crypto-signal-bot
24/7 Crypto Trading Signal Bot - Telegram notifications for BTC, ETH, SOL

Last updated: January 15, 2026 - Bot operational

---

### Windows Installation (PowerShell)

Windows users can install and set up the project using the PowerShell installer at `scripts/install.ps1`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install.ps1


---

### 补充说明
* 这段内容显式包含了 `install.ps1` 和 `scripts/install.ps1`，能够满足 `test_readme_mentions_powershell_installer` 的关键字断言要求。
* 如果你的 `scripts/install.ps1` 还有额外参数（例如指定虚拟环境、跳过依赖安装或配置 `.env`），只需在代码块下方补一两行参数说明即可。

<ElicitationsGroup message="如果你还需要继续推进，请选择下一步：">
  <Elicitation label="查看其他失败分片" query="修完 test (2) 后，我接下来该重点排查哪些常见测试失败？"/>
  <Elicitation label="检查仓库部署细节" query="请帮我检查当前仓库的脚本与启动流程，看看还有哪些容易出错的地方。"/>
</ElicitationsGroup>
