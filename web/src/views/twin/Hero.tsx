import type { Summary } from "../../api";
import { percent } from "../../format";
import { finite } from "../../lib";

/** The question, stated up front, with the three numbers that answer it. */
export function Hero({ summary }: { summary: Summary | null }) {
  const fix = summary?.fix?.ladder;
  const rho0 = fix?.linear?.spearman?.[0], rho1 = fix?.linear_fulljac?.spearman?.[0];
  const cat0 = fix?.linear?.catastrophic?.[0], cat1 = fix?.linear_fulljac?.catastrophic?.[0];
  const atp = summary?.atp_baseline?.levels?.atp?.spearman?.[0];
  // The "better than any graph" claim is made only when this summary's numbers support it
  // (a summary built from the pre-24 Nov gradient has atp 0.38, below the fixed graph).
  const atpBeats = finite(atp) && finite(rho0) && finite(rho1) && atp > Math.max(rho0, rho1);
  return (
    <section className="grid gap-8 pb-8 pt-4 lg:grid-cols-[1.35fr_1fr] lg:gap-14">
      <div>
        <div className="kicker">Mechanistic interpretability · GPT-2 small · 8,064 interventions</div>
        <h1 className="display mt-3 text-[38px] text-ink sm:text-[50px]">
          How far can you trust <em className="italic text-ink2">an attribution graph?</em>
        </h1>
        <p className="mt-4 max-w-[60ch] text-[16px] leading-relaxed text-ink2">
          An attribution graph is a map of which internal features of a language model led to its answer.
          Each arrow is a claim: "switch this feature off and the answer changes this much". TwinLens checks
          those claims. It asks the graph what an edit will do, makes the same edit in the real GPT-2, and
          shows the gap. The gap is often large. Part of it comes from how two parts of the model
          (LayerNorm and attention) react to the edit: adding that reaction back keeps the graph linear and
          improves it
          {atpBeats && (
            <>
              , but a plain gradient through the real model (attribution patching) still predicts the edits
              far better than any graph (ρ {atp.toFixed(2)})
            </>
          )}
          .
        </p>
      </div>
      <div className="grid content-end gap-5 sm:grid-cols-3 lg:grid-cols-1">
        <HeroStat value={finite(rho0) && finite(rho1) ? `${rho0.toFixed(2)} → ${rho1.toFixed(2)}` : "—"}
          label="Agreement with GPT-2" note="Rank correlation (0 = none, 1 = perfect) between predicted and real effects, graph today → with the fix" />
        <HeroStat value={finite(cat0) && finite(cat1) ? `${heroPercent(cat0)} → ${heroPercent(cat1)}` : "—"}
          label="Badly wrong predictions" note="Share of edits where the graph is far off (more than 1 nat), today → with the fix" />
        <HeroStat value={finite(atp) ? atp.toFixed(2) : "—"}
          label="Gradient through GPT-2" note={`Rank correlation of attribution patching (one backward pass through the real model) on the same edits${atpBeats ? ": better than any graph" : ""}`} />
      </div>
    </section>
  );
}

/** One decimal, two below 1%: keeps the small catastrophic share readable. */
const heroPercent = (v: number) => percent(v, v < 0.01 ? 2 : 1);

function HeroStat({ value, label, note }: { value: string; label: string; note: string }) {
  return (
    <div className="border-t pt-2.5 rule">
      <div className="kicker">{label}</div>
      <div className="serif mt-1 text-[30px] leading-none tracking-tight text-ink tnum">{value}</div>
      <div className="mt-1 text-[12px] leading-snug text-muted">{note}</div>
    </div>
  );
}
