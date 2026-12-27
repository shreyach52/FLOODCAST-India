// Format a complete coordinate pair for the station details panel.
function formatCoordinates(lat, lon) {
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return "\u2014";
  const northSouth = lat < 0 ? "S" : "N";
  const eastWest = lon < 0 ? "W" : "E";
  return `${Math.abs(lat).toFixed(4)}\u00b0 ${northSouth}, ${Math.abs(lon).toFixed(4)}\u00b0 ${eastWest}`;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { formatCoordinates };
}
