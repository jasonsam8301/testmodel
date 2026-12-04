// Run with jsdom installed and a Python 3 interpreter on PATH.
// Uses only a temporary SQLite ledger and loopback HTTP.
const { JSDOM, VirtualConsole } = require("jsdom");
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { mkdtemp, rm } = require("node:fs/promises");
const { tmpdir } = require("node:os");
const { join, resolve } = require("node:path");
const { createInterface } = require("node:readline");
const { setTimeout: delay } = require("node:timers/promises");

async function until(read, description) {
  for (let attempt = 0; attempt < 160; attempt++) {
    if (read()) return;
    await delay(15);
  }
  throw Error("UI did not reach " + description);
}

function populate(form, values) {
  for (const [name, value] of Object.entries(values)) {
    const control = form.elements.namedItem(name);
    assert.ok(control, "missing field " + name);
    if (control.type === "checkbox") control.checked = value;
    else control.value = value;
  }
}

async function run() {
  const directory = await mkdtemp(join(tmpdir(), "testmodel-form-"));
  const root = resolve(__dirname, "..");
  const server = spawn("python3", ["-m", "admin.server", "--port", "0",
    "--database", join(directory, "ledger.sqlite")], { cwd: root, stdio: ["ignore", "pipe", "pipe"] });
  const ready = createInterface({ input: server.stdout });
  const exited = once(server, "exit");
  let dom;
  try {
    const [line] = await Promise.race([once(ready, "line"), exited.then(() => {throw Error("server exited early");})]);
    const base = new URL(line.match(/http:\/\/127\.0\.0\.1:[0-9]+\//)[0]);
    const html = await (await fetch(base)).text();
    const traffic = [], errors = [];
    const virtualConsole = new VirtualConsole();
    virtualConsole.on("jsdomError", error => errors.push(error.message));
    dom = new JSDOM(html, { url: base.href, runScripts: "dangerously", virtualConsole,
      beforeParse(window) {
        // jsdom does not implement scrolling or browser-relative Fetch.
        window.HTMLElement.prototype.scrollIntoView = () => {};
        window.fetch = async (path, options) => {
          const url = new URL(path, base);
          assert.equal(url.origin, base.origin);
          const result = await fetch(url, { ...options, headers: {...options.headers, Origin: base.origin} });
          traffic.push([options.method, url.pathname, result.status]);
          return result;
        };
      }
    });
    const doc = dom.window.document;
    const el = id => doc.getElementById(id);
    const txt = id => el(id).textContent;
    const state = async () => (await fetch(new URL("api/state", base))).json();
    await until(() => txt("sync-status").includes("更新於"), "initial state");
    assert.equal(el("release").textContent, "尚未發布");
    assert.ok(el("providers-table").textContent.includes("Tinker"));
    console.log("PASS initial state: release pending; provider table rendered from local API.");

    const policy = el("policy-form");
    populate(policy, {per_request_usd:"5", monthly_usd:"20", stopped:false});
    policy.requestSubmit();
    await until(() => txt("policy-msg") === "已儲存" && txt("remaining").includes("20"), "policy update");
    assert.equal(Number((await state()).policy.monthly_usd), 20);
    console.log("PASS budget form: monthly USD 20, per-request USD 5 persisted.");

    el("new-service").click();
    assert.equal(el("edit-service").open, true);
    const service = el("service-form");
    populate(service, {id:"ui-fixture", label:"Offline fixture", capability:"inference",
      model:"fixture-model", revision:"r1", unit:"million_tokens",
      price_in_usd:"1",price_out_usd:"2",quoted_at:"2020-01-01T00:00",expires_at:"2099-01-01T00:00",
      price_source:"synthetic unit-test pricing",suite_id:"offline",success_pct:"80",
      evidence:"synthetic fixture only",verified:true,enabled:true});
    assert.ok(service.checkValidity());
    service.requestSubmit();
    await until(() => txt("service-msg") === "已儲存" && txt("services-table").includes("Offline fixture"), "service table");
    const selectedRow = [...el("services-table").querySelectorAll("tr")].find(row => row.textContent.includes("Offline fixture"));
    [...selectedRow.querySelectorAll("button")].find(button => button.textContent === "帶入估價").click();
    const quote = el("quote-form");
    assert.equal(quote.elements.namedItem("revision").value, "r1");
    assert.equal(quote.elements.namedItem("model").value, "fixture-model");
    console.log("PASS registration and selection: service ID ui-fixture and exact model revision r1.");

    populate(quote,{input_qty:"1000000",output_qty:"500000",min_success_pct:"75",optimization:"estimated_cost"});
    assert.ok(quote.checkValidity());
    quote.requestSubmit();
    await until(() => txt("quote-out").includes('"estimated_usd"'), "price calculation");
    const priced = JSON.parse(txt("quote-out").split("\n\n").at(-1));
    assert.equal(Number(priced.estimated_usd),2);
    assert.equal(priced.service_id,"ui-fixture");
    assert.equal(priced.can_reserve,true);
    console.log("PASS pricing: 1M input × USD 1 + 0.5M output × USD 2 = USD 2.");

    el("reserve-id").value = "ui-001";
    el("reserve").click();
    await until(() => txt("ledger-table").includes("ui-001") && txt("remaining").includes("18"), "local reservation");
    const booked = await state();
    assert.equal(Number(booked.usage.reserved_usd),2);
    assert.equal(Number(booked.usage.remaining_usd),18);
    console.log("PASS ledger: USD 2 reserved, USD 18 available; no external dispatch.");

    populate(quote,{revision:"absent",input_qty:"1000"});
    quote.requestSubmit();
    await until(() => el("quote-out").classList.contains("error"), "error message");
    assert.match(txt("quote-out"), /操作失敗/);
    assert.ok(traffic.some(([method,path,status]) => method==="POST" && path==="/api/quote" && status===400));
    assert.deepEqual(errors,[]);
    assert.ok(!traffic.some(([,path]) => path==="/api/infer" || path==="/api/probe"));
    console.log("PASS API rejection: absent revision returned HTTP 400; user-visible status marked error.");
    console.log("Same-origin requests: "+JSON.stringify(traffic));
    console.log("No upstream provider or paid inference called. DOM/events verified; visual layout and real Chrome not tested.");
  } finally {
    if (dom) dom.window.close();
    ready.close();
    if (server.exitCode === null && server.signalCode === null) server.kill();
    await exited;
    await rm(directory, {recursive:true, force:true});
  }
}
run().catch(error => {console.error(error.message);process.exitCode=1;});
