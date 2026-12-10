# MD_AutoBuilding

A QGIS plugin that captures a building outline automatically: click **two corners of one wall** on your aerial/satellite image and the whole footprint, with **90-degree corners**, is captured and saved into the active polygon layer. (A single-click mode is also available in Settings.)

## How it works

0. You click two corners of one wall. This fixes the exact building direction and the first edge; the software finds which side of the wall is the roof.
1. Renders the visible raster layers around your click.
2. Learns the roof's colour ratios and typical brightness, then selects the whole connected roof (sunlit and shaded facets together). Dark shadow gaps between houses act as barriers.
3. Measures the building's direction from the full outline, straightens it and removes tiny steps.
4. Saves the polygon (exact 90-degree angles) to the active polygon layer and selects it.
5. The tool stays active so you can click the next building.

## Install via QGIS plugin repository

1. **Plugins → Manage and Install Plugins → Settings → Add...**
2. Name: `MD_AutoBuilding`
3. URL: `https://raw.githubusercontent.com/modidev-varkala/MD_AutoBuilding/main/plugins.xml`
4. Open the **All** tab, search for `MD_AutoBuilding` and install it. (The plugin is flagged *experimental*: enable **Show also experimental plugins** in the Settings tab to see it.)

## Usage

1. Show an aerial/satellite raster layer and select your building polygon layer as the active layer.
2. Start the tool (toolbar icon or `Ctrl+Alt+A`).
3. Zoom so the building fits comfortably on screen, then click **two corners of one wall** (for example the two ends of the left wall). The rest is captured automatically.

| Key | Action |
|-----|--------|
| `Ctrl+Alt+A` | Start MD_AutoBuilding |
| `F` | Flip to the other side of the wall (if the wrong side was taken) |
| `+` / `-` | Increase / decrease colour tolerance |
| `Backspace` / `Ctrl+Z` | Remove the last captured building |
| `Esc` | Cancel a pending first point; press again to exit the tool |

**Plugins → MD_AutoBuilding → Settings...** lets you set colour tolerance, auto-expand tolerance, smoothing (minimum edge length) and capture window size.

## Tips

- Clicked the wall but the outline is on the wrong side? Press `F`. Roof partly selected? Press `+`. Spilling onto ground/neighbours? Press `-`.
- Large buildings: the plugin retries automatically with a bigger window; you can also raise the capture window size in Settings.
- Houses in a row with no gap between roofs, or a driveway/patio that has the same colour *and* brightness as the roof, can still merge. Lower the tolerance (`-`) or turn off auto-expand in Settings, then check the result.
- Works on the pixels you see on screen, so zoom level affects detail. Results are a starting point: check them against the imagery.

## Limitations

Detection is colour-based, so roofs with several different materials/colours, or roofs touching similarly coloured ground, may need tolerance changes or manual correction. Only raster layers are analysed.

## Compatibility

QGIS 3.22 or later (uses the NumPy library bundled with QGIS).

## Author

modidev
