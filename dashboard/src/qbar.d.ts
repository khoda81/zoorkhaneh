import type { DecimalStep } from "@qbar/qbar";
import type { QDialElement, QSliderElement } from "@qbar/qbar/element";
import type { HTMLAttributes } from "svelte/elements";

type Track<T extends QSliderElement<DecimalStep>> = HTMLAttributes<T> &
  Pick<T, "orientation" | "scale" | "value">;

declare module "svelte/elements" {
  interface SvelteHTMLElements {
    "q-dial": Track<QDialElement<DecimalStep>> &
      Pick<QDialElement<DecimalStep>, "track"> & {
        disabled?: boolean;
        format?: (value: number) => string;
      };
    "q-slider": Track<QSliderElement<DecimalStep>> & Pick<QSliderElement<DecimalStep>, "quantile">;
  }
}
