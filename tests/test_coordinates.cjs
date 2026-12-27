const test = require("node:test");
const assert = require("node:assert/strict");
const { formatCoordinates } = require("../frontend/dashboard/static/coordinates.js");

test("formats complete coordinates with their hemispheres", () => {
  assert.equal(formatCoordinates(12.34567, 78.12345), "12.3457\u00b0 N, 78.1235\u00b0 E");
  assert.equal(formatCoordinates(-12, -78), "12.0000\u00b0 S, 78.0000\u00b0 W");
  assert.equal(formatCoordinates(0, 0), "0.0000\u00b0 N, 0.0000\u00b0 E");
});

test("shows no location when either coordinate is missing or invalid", () => {
  for (const [lat, lon] of [[null, 10], [10, null], [undefined, 10], [NaN, 10], [10, Infinity]]) {
    assert.equal(formatCoordinates(lat, lon), "\u2014");
  }
});
