// Station observations are required; forecast and weather files are optional.
async function loadStationParts(api, stationId) {
  const id = encodeURIComponent(stationId);
  const optional = async (path, label) => {
    try {
      return await api(path);
    } catch {
      return { available: false, reason: label + " could not be loaded" };
    }
  };
  const [st, fc, wx] = await Promise.all([
    api(`station/${id}?days=365`),
    optional(`forecasts/${id}`, "Forecast data"),
    optional(`weather/${id}`, "Weather data"),
  ]);
  return { st, fc, wx };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { loadStationParts };
}
