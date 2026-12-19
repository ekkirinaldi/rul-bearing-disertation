import { Composition, Folder } from "remotion";
import { TitleCard } from "./TitleCard";

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Folder name="Setup">
        <Composition
          id="ThemeTest"
          component={TitleCard}
          durationInFrames={90}
          fps={30}
          width={1920}
          height={1080}
          defaultProps={{
            title: "Kerangka Diagnosis–Prognosis Bearing",
            subtitle: "Uji tema animasi: warna dan huruf mengikuti deck sidang",
            style: {
              backgroundColor: "#FFFFFF",
              flexDirection: "column",
              padding: 120,
              justifyContent: "center",
              alignItems: "center",
            },
          }}
        />
      </Folder>
    </>
  );
};
