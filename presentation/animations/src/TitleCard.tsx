import { Easing, interpolate, Interactive, useCurrentFrame, useVideoConfig } from "remotion";
import { colors, sans } from "./theme";

type Props = {
  readonly title: string;
  readonly subtitle: string;
};

const TitleCardInner = ({ title, subtitle }: Props) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  return (
    <>
      <Interactive.Div
        name="Accent rule"
        style={{
          width: 160,
          height: 8,
          backgroundColor: colors.gold,
          marginBottom: 40,
          scale: interpolate(frame, [0, 0.6 * fps], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
            easing: Easing.bezier(0.16, 1, 0.3, 1),
          }),
        }}
      />
      <Interactive.Div
        name="Title"
        style={{
          fontFamily: sans,
          fontWeight: 700,
          fontSize: 110,
          color: colors.navy,
          textAlign: "center",
          opacity: interpolate(frame, [0.2 * fps, 0.9 * fps], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          }),
          translate: `0px ${interpolate(frame, [0.2 * fps, 0.9 * fps], [40, 0], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
            easing: Easing.bezier(0.16, 1, 0.3, 1),
          })}px`,
        }}
      >
        {title}
      </Interactive.Div>
      <Interactive.Div
        name="Subtitle"
        style={{
          fontFamily: sans,
          fontWeight: 400,
          fontSize: 52,
          color: colors.slate,
          marginTop: 24,
          textAlign: "center",
          opacity: interpolate(frame, [0.7 * fps, 1.4 * fps], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          }),
        }}
      >
        {subtitle}
      </Interactive.Div>
    </>
  );
};

export const TitleCard = Interactive.create({
  Component: TitleCardInner,
  layout: "absolute-fill",
  schema: {
    ...Interactive.backgroundSchema,
    title: { type: "string", default: "", description: "Title" },
    subtitle: { type: "string", default: "", description: "Subtitle" },
  },
});
