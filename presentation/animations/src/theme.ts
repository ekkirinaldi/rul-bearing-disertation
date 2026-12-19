import { loadFont as loadSans } from "@remotion/google-fonts/SourceSans3";
import { loadFont as loadSerif } from "@remotion/google-fonts/SourceSerif4";

// Palette taken from "Slide Pak Toto Sidang V3.pptx" (most-used colours in the
// slide XML). The deck is light: white slides, navy text, gold highlights.
export const colors = {
  background: "#FFFFFF",
  navy: "#16284B", // dark header bars, emphasis boxes
  ink: "#1F2A3D", // body text
  slate: "#5A6478", // secondary text, labels
  steel: "#B0B5BC", // rules, inactive strokes
  grid: "#DCE2EC", // table lines, light fills
  tint: "#EEF1F7", // panel fill
  tintLight: "#F4F6FA",
  sky: "#C8D2E6", // highlighted cells
  gold: "#B8923B", // accent (key numbers, the "answer")
  goldDark: "#8A6D23",
} as const;

export const { fontFamily: sans } = loadSans("normal", {
  weights: ["400", "600", "700"],
  subsets: ["latin"],
});

export const { fontFamily: serif } = loadSerif("normal", {
  weights: ["400", "600"],
  subsets: ["latin"],
});

// The deck is 16:9 (screen16x9). Render at 1080p so a clip fills a slide.
export const video = {
  width: 1920,
  height: 1080,
  fps: 30,
} as const;
