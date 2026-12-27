const test = require("node:test");
const assert = require("node:assert/strict");
const { loadStationParts } = require("../frontend/dashboard/static/station-loader.js");

test("loads all station sections and encodes the station id", async () => {
  const paths = [];
  const result = await loadStationParts(async (path) => {
    paths.push(path);
    return { path };
  }, "river / 1");
  assert.equal(result.st.path, "station/river%20%2F%201?days=365");
  assert.equal(paths.length, 3);
});

test("keeps observations when optional sections fail", async () => {
  const result = await loadStationParts(async (path) => {
    if (!path.startsWith("station/")) throw new Error("unavailable");
    return { id: "A" };
  }, "A");
  assert.equal(result.st.id, "A");
  assert.equal(result.fc.available, false);
  assert.equal(result.wx.available, false);
});

test("reports failure when required observations cannot load", async () => {
  await assert.rejects(loadStationParts(async (path) => {
    if (path.startsWith("station/")) throw new Error("station unavailable");
    return {};
  }, "A"), /station unavailable/);
});
