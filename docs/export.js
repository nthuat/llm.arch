// Browser-side exports: SVG file, PNG file, share link.

const PNG_SCALE = 2;

export const slug = (text) => text.replace(/[^\w.-]+/g, "_").replace(/^_+|_+$/g, "") || "architecture";

function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

export function downloadSvg(svg, name) {
  saveBlob(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }), `${slug(name)}.svg`);
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("The browser could not render the SVG to an image."));
    img.src = url;
  });
}

/** Rasterise the SVG at 2x on a white background. */
export async function downloadPng(svg, name) {
  const svgUrl = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }));
  try {
    const img = await loadImage(svgUrl);
    const canvas = Object.assign(document.createElement("canvas"), { width: img.naturalWidth * PNG_SCALE, height: img.naturalHeight * PNG_SCALE });
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("The browser could not encode the PNG.");
    saveBlob(blob, `${slug(name)}.png`);
  } finally {
    URL.revokeObjectURL(svgUrl);
  }
}

/** Copy to the clipboard; on failure select the text in `field` so the user can copy it. Returns true if copied. */
export async function copyLink(url, field) {
  try {
    await navigator.clipboard.writeText(url);
    return true;
  } catch {
    field.hidden = false;
    field.value = url;
    field.focus();
    field.select();
    return false;
  }
}
