"use strict";
// Words and places for "Explore light". Edit freely: no logic lives here, only content.
// Coordinates were checked against the Landsat data itself (each sits inside a patch of
// one surface, not on an edge). If you add a place, pin it on the site first and make
// sure its curve and its "Through time" line really show what your text says.

// Answer choices for the mystery pixels.
const SURFACES = {
  plants: "Healthy plants",
  pasture: "Dry pasture",
  burned: "Burned forest",
  water: "Water",
  city: "City surfaces",
  soil: "Bare soil or sand",
};

// ---------------------------------------------------------------------------
// Predict first, then look. `tag` replaces the "Predict first" label.
// ---------------------------------------------------------------------------
const PREDICTIONS = {
  "nir-park": {
    question: "Imagine looking at Central Park in near infrared, a light you can’t see. Next to the buildings around it, the park will look…",
    options: ["darker", "about the same", "much brighter"],
    right: 2,
    explain: "In red light the park is darker than the streets. In near infrared it glows: healthy leaves bounce back " +
      "a third to a half of it. Switch between Red and NIR below to see the park flip.",
    show: { label: "Show me near infrared", area: "nyc", center: [40.7812, -73.9665], zoom: 13, view: { kind: "band", band: "nir" } },
  },
  "why-red": {
    tag: "Think it through",
    question: "In “False color: plants”, parks turn bright red. Why?",
    options: ["The leaves are hot", "Near infrared is controlling the screen’s red", "Leaves reflect a lot of red light"],
    right: 1,
    explain: "Leaves reflect a lot of near infrared, and in this picture near infrared is what makes the screen red. " +
      "It has nothing to do with heat. Leaves actually <i>absorb</i> red light.",
    show: { label: "Show me that picture", area: "nyc", center: [40.7812, -73.9665], zoom: 13, view: { kind: "mix", rgb: ["nir", "red", "green"] } },
  },
  "why-divide": {
    question: "A cloud dims the sunlight on a lawn by half. Both bands drop by half. What happens to the lawn’s NDVI?",
    options: ["It drops by half", "It stays the same", "It doubles"],
    right: 1,
    explain: "The difference is cut in half, but so is the sum, so the ratio doesn’t move. That is why scientists divide: " +
      "it lets them compare sunny, hazy and shaded places.",
  },
};

// ---------------------------------------------------------------------------
// The indices. `paint` colors the cutoff map.
// ---------------------------------------------------------------------------
const INDEX_CONTENT = {
  ndvi: {
    name: "NDVI", measures: "green plants",
    low: "no plants", high: "dense plants",
    paint: "#1f8a3b", paintLabel: "counted as green", areaTitle: "How much is green?",
    why: [
      "<b>Normalized Difference Vegetation Index.</b> Healthy leaves absorb red (for photosynthesis) and reflect near " +
        "infrared. The bigger that gap, the closer NDVI gets to 1.",
      "Pavement, sand and bare soil reflect the two about equally, so they land near 0.",
    ],
    thresholdHint: "Slide until parks are painted but streets are not. Where would you draw the line?",
  },
  ndwi: {
    name: "NDWI", measures: "open water",
    low: "plants", high: "water",
    paint: "#2b62e3", paintLabel: "counted as water", areaTitle: "How much is water?",
    why: [
      "<b>Normalized Difference Water Index.</b> Water reflects a little green and swallows nearly all near infrared. " +
        "So green beats near infrared, and NDWI goes <b>above 0</b>.",
      "Land does the opposite: plants push NDWI far below 0.",
    ],
    thresholdHint: "Zero is the usual cutoff for water. What sneaks in if you go lower?",
  },
};

// ---------------------------------------------------------------------------
// The three places. An investigation with `years` opens the change map between them;
// one with `year` opens that year's NDVI. `cutoff` sets the NDVI that counts as green.
// ---------------------------------------------------------------------------
const AREA_CONTENT = {
  nyc: {
    tab: "New York City",
    naturalMax: 0.3, // reflectance shown as full brightness in natural color
    compare: [1985, 2025],
    places: [
      { name: "Central Park woods", lat: 40.7775, lon: -73.9695 },
      { name: "Great Lawn", lat: 40.7813, lon: -73.9665 },
      { name: "Central Park Reservoir", lat: 40.7855, lon: -73.9625 },
      { name: "Times Square", lat: 40.758, lon: -73.9855 },
      { name: "Coney Island beach", lat: 40.5725, lon: -73.98 },
    ],
    quizYear: 2020,
    surfaces: ["plants", "water", "city", "soil"],
    quiz: [
      { lat: 40.588, lon: -74.133, answer: "plants", name: "forest in the Staten Island Greenbelt", explain: "Dark in red, then a huge jump to near infrared." },
      { lat: 40.7717, lon: -73.975, answer: "plants", name: "Sheep Meadow in Central Park", explain: "Grass makes the same jump. It is brighter than forest, which is full of shadows." },
      { lat: 40.615, lon: -73.86, answer: "water", name: "Jamaica Bay", explain: "Almost nothing comes back, especially in infrared." },
      { lat: 40.758, lon: -73.9855, answer: "city", name: "Times Square", explain: "Roofs and roads make a low, nearly flat line with no jump." },
      { lat: 40.5725, lon: -73.98, answer: "soil", name: "the beach at Coney Island", explain: "Sand is bright and climbs steadily from blue to shortwave infrared." },
    ],
    cases: [
      {
        title: "The dust bowl", question: "The Great Lawn in Central Park changed a lot between 1995 and 2000. Got better, or worse?",
        years: [1995, 2000], lat: 40.7813, lon: -73.9665, zoom: 15, pin: "Great Lawn",
        answer: "Better! Decades of big concerts had worn the grass down to dirt, and people called it the “Great Dust Bowl.” It was " +
          "rebuilt between 1995 and 1997. The pinned pixel’s NDVI went from 0.30 to 0.82 and has stayed there. " +
          "<a href=\"https://www.centralparknyc.org/locations/great-lawn\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
      {
        title: "The greenest corner of Manhattan", question: "Inwood Hill Park is the dark green patch at Manhattan’s northern tip. Click through the years above the map. Does it ever change?",
        year: 2025, lat: 40.8665, lon: -73.9265, zoom: 14,
        pins: [{ lat: 40.8709, lon: -73.9276, name: "Inwood Hill Park" }, { lat: 40.7813, lon: -73.9665, name: "Great Lawn" }, { lat: 40.758, lon: -73.9855, name: "Times Square" }],
        answer: "Hardly at all. NDVI here stays between 0.86 and 0.90 in every picture since 1985, and more than half of Manhattan’s greenest 1% of pixels " +
          "are in or right next to this park every time. This is Manhattan’s largest old-growth forest: it hasn’t been " +
          "cleared in a very long time.<br><br>" +
          "<b>Check it yourself:</b> in step 4, paint only NDVI of 0.86 or more. Almost all of Manhattan goes gray. What’s left? " +
          "<a href=\"https://en.wikipedia.org/wiki/Inwood_Hill_Park\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
      {
        title: "Mountain of trash", question: "This hill beside Jamaica Bay drops to almost no plants in 2005, then comes back. What was going on?",
        years: [2005, 2025], lat: 40.6452, lon: -73.8661, zoom: 14, pin: "Fountain Avenue",
        answer: "It is the old Fountain Avenue Landfill. Dumping stopped in 1985 and weeds moved in. Starting in 2002 the city sealed the " +
          "trash under a cap and new soil, which wiped the plants away, then planted thousands of trees and shrubs. Today it is " +
          "Shirley Chisholm State Park. <a href=\"https://en.wikipedia.org/wiki/Shirley_Chisholm_State_Park\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
      {
        title: "The reservoir that grew a forest", question: "In 1985 this pixel in Highland Park was water. Follow its NDVI. What is it now?",
        years: [1985, 2000], lat: 40.6892, lon: -73.8892, zoom: 15, pin: "Ridgewood Reservoir",
        answer: "The Ridgewood Reservoir was drained in 1989, and nobody planted anything. Seeds blew in, and a forest grew by itself. NDVI " +
          "climbed from 0.12 to 0.84 by 2000. Switch to NDWI in step 4: it starts just above 0 (water), then drops to −0.77. " +
          "<a href=\"https://en.wikipedia.org/wiki/Ridgewood_Reservoir\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
      {
        title: "From field to parking lot", question: "One of the biggest patches of lost green in the city is next to Co-op City, in the Bronx. What replaced it?",
        years: [1985, 1990], lat: 40.8676, lon: -73.8263, zoom: 14, pin: "Bay Plaza",
        answer: "The Bay Plaza shopping center, built in 1987 and 1988 on an open lot. NDVI fell from 0.79 to 0.12: roofs and parking. Slide " +
          "the map to “Sharp photo” to see it today. " +
          "<a href=\"https://en.wikipedia.org/wiki/Bay_Plaza_Shopping_Center\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
      {
        title: "Pier to park", question: "The Brooklyn waterfront, just south of the Brooklyn Bridge. Which year did the plants arrive?",
        years: [2005, 2015], lat: 40.7022, lon: -73.9968, zoom: 15, pin: "Pier 1",
        answer: "Pier 1 of Brooklyn Bridge Park opened in March 2010 on an old shipping pier. NDVI jumped from 0.03 in 2005 to 0.65 in 2010, " +
          "and kept rising as the trees grew. " +
          "<a href=\"https://brooklynbridgepark.org/places-to-see/pier-1/\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
      {
        title: "Did New York City get greener?", question: "Zoom out. Use the “How much is green?” chart. What has happened to the whole city since 1985? Which borough lost the most?",
        years: [1985, 2025], lat: 40.706, lon: -73.979, zoom: 11, pins: [],
        answer: "Green cover (NDVI of 0.5 or more) was about 31% in 1985 and 33% in 1990. It slid to 27% by 2005, then crept back to between 28% and 29%. Staten Island lost " +
          "the most. Manhattan ended up slightly greener.<br><br><b>Be skeptical about the small rise:</b> a new satellite, Landsat 8, took " +
          "over in 2013, and it reads NDVI slightly higher than the older ones. The drop before 2005 was measured by one kind of " +
          "satellite, so it is the safer claim. " +
          "<a href=\"https://pmc.ncbi.nlm.nih.gov/articles/PMC6999663/\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
    ],
  },

  rondonia: {
    tab: "Rondônia, Brazil",
    naturalMax: 0.22,
    compare: [1985, 2025],
    places: [
      { name: "Old rainforest", lat: -10.165, lon: -62.595, year: 2025 },
      { name: "Pasture", lat: -10.13, lon: -62.66, year: 2025 },
      { name: "Bare field", lat: -10.2982, lon: -62.6637, year: 2025 },
      { name: "Forest that grew back", lat: -10.1085, lon: -62.7382, year: 2025 },
    ],
    quizYear: 2025,
    surfaces: ["plants", "pasture", "soil", "water"],
    quiz: [
      { lat: -10.235, lon: -62.635, answer: "plants", name: "a block of rainforest", explain: "A big jump to near infrared, then a steep drop: the leaves are full of water." },
      { lat: -10.13, lon: -62.66, answer: "pasture", name: "cattle pasture in the dry season", explain: "There is still a jump to near infrared, but shortwave infrared stays high. Dry grass holds little water." },
      { lat: -10.2982, lon: -62.6637, answer: "soil", name: "a field with almost no plants", explain: "It climbs steadily. No dip in red and no jump." },
      { lat: -10.1085, lon: -62.7382, answer: "plants", name: "forest that grew back on cleared land", explain: "From space it looks just like old forest. That is a limit of the method: the same curve, but not the same wildlife." },
    ],
    cases: [
      {
        title: "Follow the road", question: "Compare 1985 with 2025. Where did the clearing begin, and what shape did it spread in?",
        cutoff: 0.76, years: [1985, 2025], lat: -10.225, lon: -62.7, zoom: 12, pins: [{ lat: -10.165, lon: -62.595, name: "Old rainforest" }, { lat: -10.2853, lon: -62.6059, name: "Cleared by 1995" }],
        answer: "It started along the highway that crosses the map from corner to corner. Straight side roads branched off it, and each farm " +
          "cleared its strip of forest. People call it the “fishbone” pattern. Much of the land is now cattle pasture. " +
          "<a href=\"https://science.nasa.gov/earth/earth-observatory/world-of-change/amazon-deforestation\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
      {
        title: "NDVI gets fooled", question: "In step 4, paint NDVI of 0.5 or more for 1985 and for 2025. Both maps are over 90% green! Was there no deforestation?",
        years: [1985, 2025], lat: -10.2, lon: -62.7, zoom: 12, pins: [{ lat: -10.165, lon: -62.595, name: "Old rainforest" }, { lat: -10.13, lon: -62.66, name: "Pasture" }],
        answer: "Grass is green too, so pasture passes an NDVI test of 0.5. Raise the cutoff to 0.76, which mostly only dense forest reaches, and the " +
          "painted area goes from 82% in 1985 to 36% in 2025. <b>One number can’t tell you everything.</b> Choosing the cutoff is part of the science.",
      },
      {
        title: "Still happening", question: "This pixel was forest in every picture for 35 years. When did that change?",
        cutoff: 0.76, years: [2020, 2025], lat: -10.1516, lon: -62.6936, zoom: 14, pin: "Newly cleared",
        answer: "Between 2020 and 2025. NDVI sat between 0.80 and 0.86 in every picture from 1985 to 2020, then fell to 0.48. " +
          "Look at the straight edges of the patch: rivers and fires don’t draw those.",
      },
      {
        title: "Forest that came back", question: "Not every change here is a loss. What happened to this pixel after 1985?",
        cutoff: 0.76, years: [1985, 1990], lat: -10.1085, lon: -62.7382, zoom: 14, pin: "Grew back",
        answer: "It was cleared land in 1985, with an NDVI of 0.44. Five years later it was 0.87, as green as the forest around it. Rainforest plants regrow fast when land is " +
          "left alone. But Landsat only sees the leaves on top. It can’t tell you whether the old trees and animals returned.",
      },
    ],
  },

  quebec: {
    tab: "Québec fire, Canada",
    naturalMax: 0.16, // northern forest is dark
    compare: [2022, 2023],
    events: [{ year: 2022.9, label: "Fire" }],
    places: [
      { name: "Burned forest", lat: 49.0548, lon: -76.849, year: 2023 },
      { name: "Unburned forest", lat: 49.14, lon: -76.95, year: 2023 },
      { name: "Lake Quévillon", lat: 49.075, lon: -76.99, year: 2023 },
      { name: "Lebel-sur-Quévillon (town)", lat: 49.056, lon: -76.975, year: 2023 },
    ],
    quizYear: 2023,
    surfaces: ["plants", "burned", "water", "soil"],
    quiz: [
      { lat: 49.14, lon: -76.95, answer: "plants", name: "forest the fire didn’t reach", explain: "Dark in red, high in near infrared, then falling: living, moist leaves." },
      { lat: 49.0481, lon: -76.6969, answer: "burned", name: "burned forest", explain: "The near infrared jump is gone, and shortwave infrared is now the highest part." },
      { lat: 49.075, lon: -76.99, answer: "water", name: "Lake Quévillon", explain: "Nearly black in every band." },
      { lat: 49.0548, lon: -76.849, answer: "burned", name: "burned forest at the edge of the lake", explain: "Dark overall, but unlike water it rises through infrared." },
    ],
    cases: [
      {
        title: "The fires that turned New York’s sky orange", question: "Compare summer 2022 with summer 2023. How far did this fire get? What stopped it in the west?",
        years: [2022, 2023], lat: 49.088, lon: -76.84, zoom: 12, pins: [{ lat: 49.0548, lon: -76.849, name: "Burned forest" }, { lat: 49.14, lon: -76.95, name: "Unburned forest" }],
        answer: "The burn runs right up to Lake Quévillon, and the town on the far shore had to evacuate twice. This was one of many fires burning in " +
          "Québec in early June 2023. Wind carried their smoke south, and on June 6 and 7 New York City had some of the worst air " +
          "quality ever recorded there. " +
          "<a href=\"https://science.nasa.gov/earth/earth-observatory/smoke-smothers-the-northeast-151433/\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
      {
        title: "Has the forest recovered?", question: "Follow two burned pixels from 2023 to 2026. Is the forest back?",
        years: [2022, 2026], lat: 49.06, lon: -76.8, zoom: 12, pins: [{ lat: 49.0548, lon: -76.849, name: "Burned forest" }, { lat: 49.0476, lon: -76.7692, name: "Slow to recover" }],
        answer: "One is nearly back to its old NDVI after three summers (0.79, and it was 0.81 before the fire). The other has only reached 0.49. But NDVI only tells " +
          "you that <i>something</i> green is growing, and low new plants count. Look at the first pin’s spectral signature in 2022 and in 2026: it " +
          "now reflects more than twice as much shortwave infrared, a sign that the moist, full canopy isn’t back. A study of burned forests in Alaska saw the " +
          "same thing: low plants and leafy trees bring NDVI back quickly. <b>The evergreen forest takes decades.</b> " +
          "<a href=\"https://doi.org/10.1088/1748-9326/ab9c4c\" target=\"_blank\" rel=\"noopener\">Source</a>",
      },
      {
        title: "Not every loss is a fire", question: "These patches lost their forest between 1995 and 2005, long before the fire. What do their shapes tell you?",
        years: [1995, 2005], lat: 49.155, lon: -76.98, zoom: 13, pins: [{ lat: 49.1719, lon: -77.0151, name: "Harvested?" }],
        answer: "The edges are too tidy for a fire. Blocks like these, with strips of trees left between them and a road running through, are typical of " +
          "logging. Follow the pin: NDVI drops from 0.81 to 0.39, then is back to 0.77 by 2015 as young trees and shrubs grow in. Shape, size and " +
          "timing are clues too, not just the index.",
      },
    ],
  },
};

// ---------------------------------------------------------------------------
// Step 6: one question per learning goal, then a transfer question.
// ---------------------------------------------------------------------------
const EXIT_QUESTIONS = [
  { id: "why-ndvi", text: "Why does NDVI use red and near infrared? What does a healthy leaf do with each one?" },
  { id: "nyc-place", text: "Pick one place in New York City that changed since 1985. What changed, when, and what is your evidence? Use at least one number." },
  { id: "real", text: "Name one thing that could make a change look real when it isn’t. How would you check?" },
  { id: "turf", text: "A soccer field looks perfectly green in a photo. How could a satellite help you tell if it is real grass or plastic turf?" },
];
