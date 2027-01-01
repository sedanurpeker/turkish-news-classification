// The page has three jobs:
// 1. Send the texts to /api/classify and keep the answers in the list "articles".
// 2. Draw the desk from this list: one area for each category and one for unsure articles.
// 3. Show one article with its marked words, and let the user change its category.

const CATEGORIES = {
  ekonomi: "Ekonomi", kultursanat: "Kültür-sanat", saglik: "Sağlık",
  siyaset: "Siyaset", spor: "Spor", teknoloji: "Teknoloji",
};
const MOST_ARTICLES = 50;

const input = document.getElementById("input");
const statusText = document.getElementById("status");
const desk = document.getElementById("desk");
const details = document.getElementById("details");
const categorySelect = document.getElementById("category");

// Each article: { text, answer, chosen }. "chosen" is the category that the user selected, or null.
let articles = [];
let opened = null;

function percent(value) {
  // The model is never completely sure, so 0% and 100% are not shown.
  return "%" + Math.min(99, Math.max(1, Math.round(100 * value)));
}

// The area of an article: the user's choice, the sure answer of the model, or "kontrol".
function areaOf(article) {
  if (article.chosen) return article.chosen;
  return article.answer.sure ? article.answer.category : "kontrol";
}

// 1. Classify
async function addArticles(texts) {
  texts = texts.map((text) => text.trim()).filter((text) => text);
  if (texts.length === 0) {
    statusText.textContent = "Önce bir haber metni ekleyin.";
    return false;
  }
  if (articles.length + texts.length > MOST_ARTICLES) {
    statusText.textContent = `Masada en fazla ${MOST_ARTICLES} haber olabilir.`;
    return false;
  }
  statusText.textContent = "Haberler ayrılıyor...";
  try {
    const response = await fetch("api/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts }),
    });
    if (!response.ok) throw new Error(response.status);
    const answers = await response.json();
    answers.forEach((answer, i) => articles.push({ text: texts[i], answer, chosen: null }));
  } catch (error) {
    statusText.textContent = error.message === "422"
      ? "Bir haber en fazla 20.000 karakter olabilir." : "Haberler ayrılamadı. Lütfen tekrar deneyin.";
    return false;
  }
  drawDesk();
  return true;
}

// 2. Desk
function drawDesk() {
  const areas = { kontrol: "Kontrol et", ...CATEGORIES };
  desk.replaceChildren();
  for (const [name, title] of Object.entries(areas)) {
    const own = articles.filter((article) => areaOf(article) === name);
    const area = element("section", name === "kontrol" ? "area check" : "area");
    const header = element("header");
    header.append(element("h2", "", title), element("span", "note", `${own.length} haber`));
    const cards = element("div", "cards");
    cards.append(...own.map(drawCard));
    area.append(header, cards);
    desk.append(area);
  }
  const unsure = articles.filter((article) => areaOf(article) === "kontrol").length;
  statusText.textContent = articles.length === 0 ? "Masada haber yok."
    : `Masada ${articles.length} haber var, ${unsure} tanesi kontrol bekliyor.`;
  document.getElementById("download").disabled = articles.length === 0;
}

function drawCard(article) {
  const card = element("button", "card");
  card.type = "button";
  card.append(element("span", "card-text", article.text), element("span", "card-note", describe(article)));
  card.addEventListener("click", () => openDetails(article));
  return card;
}

function describe(article) {
  const { category, sure, probabilities } = article.answer;
  if (article.chosen) return "Elle değiştirildi";
  if (!category) return "Metin tanınmadı";
  const value = percent(probabilities[category]);
  return sure ? `Eminlik ${value}` : `En yakın: ${CATEGORIES[category]} ${value}`;
}

// 3. Details
function openDetails(article) {
  opened = article;
  const { probabilities, words } = article.answer;
  const area = areaOf(article);
  document.getElementById("details-title").textContent = CATEGORIES[area] ?? "Kontrol et";
  document.getElementById("details-note").textContent = describe(article);
  document.getElementById("legend").hidden = words.length === 0;
  markWords(document.getElementById("details-text"), article.text, words);

  const rows = Object.entries(probabilities).map(([name, value]) => {
    const row = element("div", "probability");
    const bar = element("div", "bar");
    const fill = element("div");
    fill.style.width = `${100 * value}%`;
    bar.append(fill);
    row.append(element("span", "", CATEGORIES[name]), bar, element("span", "", percent(value)));
    return row;
  });
  document.getElementById("probabilities").replaceChildren(...rows);
  categorySelect.value = CATEGORIES[area] ? area : "";
  if (!details.open) details.showModal();
}

// Put the text into the paragraph and colour the words by their effect.
function markWords(paragraph, text, words) {
  const strongest = Math.max(...words.map((word) => Math.abs(word.effect)), 0);
  // Python counts an emoji as one character and JavaScript as two, so the text is split into characters first.
  const characters = Array.from(text);
  const part = (start, end) => characters.slice(start, end).join("");
  let position = 0;
  paragraph.replaceChildren();
  for (const word of words) {
    const strength = Math.abs(word.effect) / strongest;
    if (strength < 0.15) continue;
    const mark = element("mark", "", part(word.start, word.end));
    mark.style.background = `rgba(var(${word.effect > 0 ? "--for" : "--against"}), ${0.1 + 0.45 * strength})`;
    paragraph.append(part(position, word.start), mark);
    position = word.end;
  }
  paragraph.append(part(position, characters.length));
}

function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function download() {
  // A semicolon and the mark \ufeff let the Turkish version of Excel open the file correctly.
  const cell = (value) => `"${String(value).replace(/^([=+\-@])/, "'$1").replaceAll('"', '""')}"`;
  const lines = articles.map((article) => {
    const { category, probabilities } = article.answer;
    const area = CATEGORIES[areaOf(article)] ?? "Kontrol et";
    const value = category ? percent(probabilities[category]) : "";
    return [article.text, area, CATEGORIES[category] ?? "", value, article.chosen ? "Evet" : "Hayır"].map(cell).join(";");
  });
  const content = "\ufeff" + ["Haber;Kategori;Modelin cevabı;Eminlik;Elle değiştirildi", ...lines].join("\r\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([content], { type: "text/csv" }));
  link.download = "haberler.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}

// Events
document.getElementById("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  // A line with only --- separates two articles.
  if (await addArticles(input.value.split(/^\s*---\s*$/m))) input.value = "";
});
document.getElementById("examples").addEventListener("click", async () => {
  const response = await fetch("examples.json");
  articles = [];
  addArticles(await response.json());
});
document.getElementById("clear").addEventListener("click", () => {
  articles = [];
  input.value = "";
  drawDesk();
});
document.getElementById("download").addEventListener("click", download);
document.getElementById("close").addEventListener("click", () => details.close());

categorySelect.append(new Option("Seçin", ""), ...Object.entries(CATEGORIES).map(([value, label]) => new Option(label, value)));
categorySelect.addEventListener("change", () => {
  // Choosing the sure answer of the model again removes the manual mark.
  const { category, sure } = opened.answer;
  const value = categorySelect.value;
  opened.chosen = value === "" || (sure && value === category) ? null : value;
  drawDesk();
  openDetails(opened);
});

const modeButton = document.getElementById("mode");
function setMode(dark) {
  document.documentElement.classList.toggle("dark", dark);
  modeButton.textContent = dark ? "Açık görünüm" : "Koyu görünüm";
}
modeButton.addEventListener("click", () => setMode(!document.documentElement.classList.contains("dark")));
setMode(window.matchMedia("(prefers-color-scheme: dark)").matches);

drawDesk();
