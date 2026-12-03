import type { Location, Rect } from './types.ts';

export function rotatedRect(location: Location, viewerRotation: number): Rect | null {
  if (location.coordinate_space !== 'pdf-rotated-normalized-top-left' || !location.bbox) {
    return null;
  }
  const [left, top, right, bottom] = location.bbox;
  if (![left, top, right, bottom].every(value => Number.isFinite(value) && value >= 0 && value <= 1)
      || left >= right || top >= bottom) {
    return null;
  }

  switch ((viewerRotation % 360 + 360) % 360) {
    case 0: return [left, top, right, bottom];
    case 90: return [1 - bottom, left, 1 - top, right];
    case 180: return [1 - right, 1 - bottom, 1 - left, 1 - top];
    case 270: return [top, 1 - right, bottom, 1 - left];
    default: return null;
  }
}
