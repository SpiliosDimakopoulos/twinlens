import { describe, expect, it } from "vitest";
import { decidedAt, decidedLabel, finite, tokenText, trustBand, verdict } from "./lib";

describe("tokenText", () => {
  it("keeps whitespace visible", () => {
    expect(tokenText("\n    return")).toBe(String.raw`\n    return`);
    expect(tokenText(" Paris")).toBe(" Paris");
    expect(tokenText("<|endoftext|>")).toBe("‹start›");
  });
});

describe("decidedAt", () => {
  it("finds the first layer after which the lens never changes its mind", () => {
    expect(decidedAt({ token: " Rome", lens: [" the", " Rome", " the", " Rome", " Rome"] })).toBe(3);
    expect(decidedAt({ token: "x", lens: ["x", "x"] })).toBe(0);
  });
});

describe("decidedLabel", () => {
  it("maps lens rows to layers (row 0 is the embeddings)", () => {
    expect(decidedLabel(0)).toBe("at the embeddings");
    expect(decidedLabel(1)).toBe("by layer 0 of 11");
    expect(decidedLabel(12)).toBe("by layer 11 of 11");
  });
});

describe("trustBand", () => {
  it("maps scores to labelled bands", () => {
    expect(trustBand(0.9).status).toBe("good");
    expect(trustBand(0.5).status).toBe("warning");
    expect(trustBand(0.1).label).toMatch(/Don't trust/);
  });
});

describe("verdict", () => {
  it("calls out overstatement, sign flips and agreement", () => {
    expect(verdict(-2.03, -0.1)).toBe("The graph predicts −2.03. GPT-2 actually moves −0.10: the graph overstates the effect 20×.");
    expect(verdict(0.5, -0.4)).toMatch(/opposite direction/);
    expect(verdict(-0.5, -0.45)).toMatch(/about right/);
    expect(verdict(0.001, 0.002)).toMatch(/Neither/);
  });
});

describe("finite", () => {
  it("accepts finite numbers only", () => {
    expect(finite(0.95)).toBe(true);
    expect(finite(null)).toBe(false);
    expect(finite(undefined)).toBe(false);
    expect(finite(Number.NaN)).toBe(false);
  });
});
