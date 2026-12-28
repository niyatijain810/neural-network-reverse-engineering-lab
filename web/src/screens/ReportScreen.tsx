import { useEffect, useState } from "react";
import { api } from "../api";
import { EvidenceStamp } from "../components/EvidenceStamp";
import type { CircuitRecord } from "../types";

interface Props {
  activeCircuit: CircuitRecord | null;
}

export function ReportScreen({ activeCircuit }: Props) {
  const [markdown, setMarkdown] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!activeCircuit) {
      setMarkdown("");
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .exportCircuitReport(activeCircuit.id)
      .then((md) => {
        if (!cancelled) setMarkdown(md);
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeCircuit]);

  function handleDownload() {
    if (!markdown || !activeCircuit) return;
    const blob = new Blob([markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${activeCircuit.id}-report.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleCopy() {
    if (!markdown) return;
    await navigator.clipboard.writeText(markdown);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  return (
    <div>
      <div className="row-between" style={{ marginBottom: 12 }}>
        <div className="row">
          <h1 style={{ margin: 0 }}>5. Report</h1>
          {activeCircuit && <EvidenceStamp level={activeCircuit.evidence_level} />}
        </div>
        {markdown && (
          <div className="row">
            <button className="btn" onClick={handleCopy}>
              {copied ? "Copied" : "Copy Markdown"}
            </button>
            <button className="btn btn-primary" onClick={handleDownload}>
              Export Markdown (.md)
            </button>
          </div>
        )}
      </div>

      {error && (
        <div className="error-box" role="alert">
          <strong>Report error:</strong> <span className="mono">{error}</span>
        </div>
      )}

      {!activeCircuit ? (
        <div className="panel">
          <div className="empty-state">Save and verify a circuit first to generate a reproducible report.</div>
        </div>
      ) : loading ? (
        <div className="panel">
          <span className="mono">Generating Markdown report with embedded manifest…</span>
        </div>
      ) : (
        <div className="panel">
          <pre
            className="mono"
            style={{
              margin: 0,
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              lineHeight: 1.5,
            }}
          >
            {markdown}
          </pre>
        </div>
      )}
    </div>
  );
}
