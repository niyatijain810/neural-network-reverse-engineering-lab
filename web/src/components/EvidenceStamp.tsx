import type { EvidenceLevel } from "../types";

const LABELS: Record<EvidenceLevel, string> = {
  observed: "Observed",
  tested: "Tested",
  verified: "Verified",
};

export function EvidenceStamp({ level }: { level: EvidenceLevel }) {
  return (
    <span className={`stamp stamp-${level}`} title={`Evidence level: ${LABELS[level]}`}>
      {LABELS[level]}
    </span>
  );
}
