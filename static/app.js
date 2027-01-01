const formatNumber = (value, metric) => {
  if (metric === "auc") return Number(value).toFixed(3);
  return `${(Number(value) * 100).toFixed(1)}%`;
};

async function loadMetrics() {
  try {
    const response = await fetch("/api/metrics");
    const data = await response.json();
    window.metricData = data.methods;
    const aucMap = Object.fromEntries(data.methods.map(item => [item.key, item.auc]));
    const accMap = Object.fromEntries(data.methods.map(item => [item.key, item.acc]));
    document.getElementById("adaptedAuc").textContent = aucMap["5_coral_PSO"]?.toFixed(3) || "0.998";
    document.getElementById("baselineAuc").textContent = aucMap["1_source_only"]?.toFixed(3) || "0.999";
    document.getElementById("adaptedAcc").textContent = `${((accMap["5_coral_PSO"] || .976) * 100).toFixed(1)}%`;
    renderBars("auc");
  } catch (error) {
    renderBars("auc");
  }
}

function renderBars(metric) {
  const chart = document.getElementById("barChart");
  const fallback = [
    ["1_source_only","Source-only",.972258,.972258,.970487],
    ["2_tuned_C_only","Tuned C",.971613,.971613,.969986],
    ["3_mean_var_match","Mean/variance",.979355,.979355,.978523],
    ["4_coral_default","CORAL default",.875484,.875484,.869153],
    ["5_coral_PSO","CORAL + PSO",.976774,.976774,.975],
    ["6_coral_GA","CORAL + GA",.975366,.975366,.974],
    ["7_target_only","Target-only",.994839,.994839,.994681]
  ].map(([key,name,acc,auc,f1]) => ({key,name,acc,auc,f1}));
  const data = window.metricData || fallback;
  chart.innerHTML = data.map(item => {
    const value = Number(item[metric]);
    const height = Math.max(4, value * 88);
    return `<div class="bar-wrap"><span class="bar-value">${formatNumber(value, metric)}</span><div class="bar ${item.key === "5_coral_PSO" ? "highlight" : ""}" style="height:${height}%"></div><label>${item.name}</label></div>`;
  }).join("");
}

async function loadSamples() {
  try {
    const response = await fetch("/api/samples");
    const samples = await response.json();
    const kvasir = samples.find(item => item.dataset === "KVASIR");
    const polypgen = samples.find(item => item.dataset === "POLYPGEN");
    if (kvasir) document.getElementById("kvasirImage").style.backgroundImage = `url('${kvasir.path}')`;
    if (polypgen) document.getElementById("polypgenImage").style.backgroundImage = `url('${polypgen.path}')`;
  } catch (error) {}
}

document.querySelectorAll("#metricToggle button").forEach(button => {
  button.addEventListener("click", () => {
    document.querySelectorAll("#metricToggle button").forEach(item => item.classList.remove("active"));
    button.classList.add("active");
    renderBars(button.dataset.metric);
  });
});

document.querySelectorAll(".nav-item").forEach(link => {
  link.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach(item => item.classList.remove("active"));
    link.classList.add("active");
    document.querySelector(".sidebar").classList.remove("open");
  });
});

document.getElementById("menuButton").addEventListener("click", () => {
  document.querySelector(".sidebar").classList.toggle("open");
});

const uploadArea = document.getElementById("uploadArea");
const fileInput = document.getElementById("fileInput");
document.getElementById("browseButton").addEventListener("click", () => fileInput.click());
uploadArea.addEventListener("click", event => {
  if (event.target.id !== "browseButton") fileInput.click();
});
["dragenter","dragover"].forEach(name => uploadArea.addEventListener(name, event => {
  event.preventDefault(); uploadArea.classList.add("dragging");
}));
["dragleave","drop"].forEach(name => uploadArea.addEventListener(name, event => {
  event.preventDefault(); uploadArea.classList.remove("dragging");
}));
uploadArea.addEventListener("drop", event => {
  if (event.dataTransfer.files.length) predictFile(event.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) predictFile(fileInput.files[0]);
});

async function predictFile(file) {
  const panel = document.getElementById("predictionPanel");
  panel.innerHTML = `<div class="empty-state"><span>…</span><p>Running inference</p></div>`;
  const preview = URL.createObjectURL(file);
  const form = new FormData();
  form.append("image", file);
  try {
    const response = await fetch("/api/predict", {method:"POST", body:form});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed");
    const confidence = (data.confidence * 100).toFixed(1);
    const polypProbability = (data.probability * 100).toFixed(1);
    panel.innerHTML = `
      <img class="prediction-image" src="${preview}" alt="Uploaded endoscopic image">
      <div class="result-label"><strong>${data.prediction}</strong><span>${confidence}% confidence</span></div>
      <p class="result-explanation">Confidence shows how strongly the model favors its answer. It can still be wrong.</p>
      <div class="probability-heading"><span>Estimated chance of Polyp</span><strong>${polypProbability}%</strong></div>
      <div class="probability" role="img" aria-label="Estimated chance of Polyp: ${polypProbability}%"><div style="width:${polypProbability}%"></div></div>
      <p class="result-note">Model estimate only, not a medical diagnosis.</p>`;
  } catch (error) {
    panel.innerHTML = `<div class="error">${error.message}</div>`;
  }
}

loadMetrics();
loadSamples();
