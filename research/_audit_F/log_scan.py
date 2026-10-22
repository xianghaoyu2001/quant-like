"""只读日志扫描：aiq.log 里推送/LLM/微信相关失败模式的计数与最近样本。"""
import collections
import io
import re

LOG = r"E:\aiq-portable\data\logs\aiq.log"
pats = {
    "微信长轮询异常(含TLS)": re.compile(r"微信长轮询异常"),
    "微信长轮询网络异常": re.compile(r"微信长轮询网络异常"),
    "SSLCertVerification": re.compile(r"SSLCertVerification|CERTIFICATE_VERIFY_FAILED|certificate verify failed"),
    "微信推送失败已邮件兜底": re.compile(r"微信推送失败，已邮件兜底"),
    "微信异常转邮件": re.compile(r"微信推送异常（转邮件兜底）"),
    "微信与邮件均失败": re.compile(r"微信与邮件兜底均失败"),
    "无有效 context_token": re.compile(r"无有效 context_token|context_token"),
    "errcode=-14/会话失效": re.compile(r"errcode=-14|会话已失效"),
    "LLM预算已用尽": re.compile(r"预算已用尽"),
    "新闻情绪分析失败": re.compile(r"新闻情绪分析失败"),
    "情绪并发超时": re.compile(r"情绪并发调用超时"),
    "浅层裁定失败": re.compile(r"浅层裁定失败"),
    "agent分析失败": re.compile(r"agent 分析失败"),
    "智能体缓存命中": re.compile(r"智能体裁定缓存命中"),
    "推送结果": re.compile(r"推送结果"),
    "今日推送已达上限": re.compile(r"推送已达上限"),
    "非致命阶段失败": re.compile(r"非致命阶段"),
    "致命阶段失败": re.compile(r"致命阶段"),
    "周期完成": re.compile(r"\] 完成: universe="),
    "skip_overlap": re.compile(r"skip_overlap"),
    "execv重启": re.compile(r"调度主循环已停滞|execv"),
}
cnt = collections.Counter()
last = {}
with io.open(LOG, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        for k, p in pats.items():
            if p.search(line):
                cnt[k] += 1
                last[k] = line.rstrip()[:210]
print("=== 计数 ===")
for k in pats:
    print(f"{cnt[k]:8d}  {k}")
print("\n=== 每类最近一条 ===")
for k in pats:
    if k in last:
        print(f"--- {k}\n    {last[k]}")

# 最近 60 行
print("\n=== 文件末尾 40 行 ===")
with io.open(LOG, "r", encoding="utf-8", errors="replace") as f:
    tail = collections.deque(f, maxlen=40)
for ln in tail:
    print(ln.rstrip()[:220])
