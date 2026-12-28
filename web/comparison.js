"use strict";
const $ = id => document.getElementById(id);
const upload = $("upload");
let report, selected, csrf, generation = 0;
const query = new URLSearchParams(location.search);
const inspectionFromLink = query.get("inspection");
const validId = id => /^[a-f0-9]{32}$/.test(id || "");
const guide = "Click an affected panel in the photo or select a finding.";
const title = text => (text || "").replaceAll("_", " ");
const partLabel = a => (["left", "right"].includes(a.side) ? a.side + " " : "") + title(a.name);

function seamSelection(row) {
    if (row?.damage_type === "missing part") return "Missing part / Mask only";
    if (row?.seamGroup) return "Linked by proximity to " + row.members.map(m => partLabel(m.assignment)).join(", ") + ".";
    if (row?.ownership_state === "edge_supported" && row.damage_type === "dislocation") return "Linked by proximity to " + partLabel(row.assignment) + ".";
    return null;
}
function status(message, error = false) {
    $("status").textContent = message;
    $("status").toggleAttribute("data-error", error);
}
async function fetchJson(url, options) {
    const response = await fetch(url, options);
    const body = await response.json();
    if (!response.ok) {
        throw Object.assign(Error(body.detail?.message || "Request failed (" + response.status + ")"),
                            {httpStatus:response.status});
    }
    return body;
}
const reportUrl = () => "/v3/inspections/" + encodeURIComponent(report.inspection_id);
let groupMap = {}, layerRequest = 0;
function visibleRows(shown) {
    const groups = groupMap.local || [];
    const byId = new Map(shown.findings.map(r => [r.id,r]));
    const grouped = new Map();
    for (const g of groups) {
        if (g.ids.every(id => byId.has(id))) g.ids.forEach(id => grouped.set(id,g));
    }
    const result = [], seen = new Set();
    let extraLinks = 0;
    for (const row of shown.findings) {
        const g = grouped.get(row.id);
        if (!g) { result.push(row); continue; }
        if (seen.has(g)) continue;
        seen.add(g);
        const members = g.ids.map(id => byId.get(id));
        const first = members[0];
        const mixed = new Set(members.map(m => m.review)).size > 1;
        const confidence = members.every(m => m.assignment.confidence==="high") ? "high" : "medium";
        if (g.seam) extraLinks += members.length - 1;
        result.push({...first, members, seamGroup:Boolean(g.seam), reason:null, review:mixed ? "mixed" : first.review,
            damage_confidence:members.some(m => m.damage_confidence==="high") ? "high" : "medium",
            assignment:{...first.assignment,share:g.share,confidence}});
    }
    $("groupControls").hidden = !seen.size;
    $("groupCount").textContent = result.length + " findings from " + (shown.findings.length - extraLinks) + " detections";
    $("rawMasksLabel").textContent = extraLinks ? "Show individual detections and part links" : "Show individual detections";
    return $("rawMasks").checked ? shown.findings : result;
}
function render(value) {
    report = value;
    $("result").hidden = false;
    $("baseline").href = value.baseline_url;
    if (!$("photo").hasAttribute("src")) $("photo").src = value.original_url;
    const shown = value.local;
    for (const button of $("layers").querySelectorAll("button:not([data-layer=original]):not([data-layer=model-comparison])")) {
        button.disabled = (selected?.damage_type === "missing part" && button.dataset.layer !== "damage") || !shown.findings.some(r => button.dataset.layer==="damage" || r.assignment.part_id);
    }
    const parts = Object.fromEntries(shown.parts.map(p => [p.id, p]));
    const panels = new Map();
    for (const row of shown.findings) {
        const a = row.assignment;
        if (!a.part_id) continue;
        panels.set(a.part_id,partLabel(a));
    }
    const names = [...panels.values()];
    $("panelSelect").replaceChildren(new Option("Choose a part",""),
        ...Array.from(panels,([pid,name])=>new Option(name+(names.filter(n=>n===name).length>1 ? " ("+pid+")":""),pid)));
    $("panelSelect").value = selected?.assignment.part_id || "";
    $("panelSelect").disabled = $("allDamage").disabled = !panels.size;
    const visible = visibleRows(shown);
    const counts = new Map(), positions = new Map();
    const key = row => JSON.stringify([row.assignment.name,row.damage_type]);
    visible.forEach(row => counts.set(key(row),(counts.get(key(row))||0)+1));
    const rows = visible.map(row => {
        const pick = document.createElement("button");
        const name = title(row.assignment.name) || "Unassigned";
        const note = row.ownership_state === "edge_supported" ? " \u00b7 Edge-supported" : "";
        pick.textContent = row.seamGroup
            ? "Dislocation \u00b7 " + row.members.length + " linked parts \u00b7 " + row.damage_confidence + note
            : (row.damage_type === "missing part" ? "" : name + " \u00b7 ") + title(row.damage_type) + " \u00b7 " + row.damage_confidence + note;
        const k = key(row);
        positions.set(k,(positions.get(k)||0)+1);
        const details = [];
        if (counts.get(k)>1) details.push(($("rawMasks").checked ? "Detection " : "Area ") + positions.get(k) + " of " + counts.get(k));
        if (row.seamGroup) details.push(row.members.map(m => partLabel(m.assignment)).join(" / "));
        else if (row.members) details.push(row.members.length + " overlapping detections");
        if (details.length) {
            const small = document.createElement("small");
            small.textContent = details.join(" / ");
            pick.append(small);
        }
        pick.setAttribute("aria-pressed", String(selected?.id === row.id));
        pick.dataset.ids = (row.members || [row]).map(r=>r.id).join(",");
        pick.dataset.assigned = String(Boolean(row.assignment.part_id));
        pick.onclick = () => {
            const mode = pick.dataset.mode || (!$("legend").hidden && row.assignment.part_id ? "panel" : null) || ($("layers").querySelector('[data-layer=part]').getAttribute("aria-pressed")==="true" && row.assignment.part_id ? "part" : "damage");
            selected = row;
            $("selection").textContent = row.assignment.share === null ? "Overlap unavailable" :
                (row.assignment.share * 100).toFixed(1) + (row.members ? "% of the combined damage overlaps this part" : "% of the original connected defect overlaps this part");
            if (row.assignment.name) $("selection").textContent += " \u00b7 Part confidence " + row.assignment.confidence;
            if (row.reason) $("selection").textContent += " \u00b7 " + title(row.reason);
            if (seamSelection(row)) $("selection").textContent = seamSelection(row);
            render(report);
            if (mode==="panel") showPanel();
            else showLayer(mode).catch(err => status(err.message, true));
        };
        return pick;
    });
    for (const joint of shown.joints) {
        const detail = document.createElement("p");
        detail.textContent = joint.part_ids.map(id => title(parts[id]?.name || id) +
            (joint.displaced_ids.includes(id) ? " (displaced)" : joint.state === "verified" ? " (involved)" : ""))
            .join(" \u00b7 ") + " \u00b7 " + title(joint.reason);
        rows.push(detail);
    }
    for (const entry of shown.exclusions) {
        const detail = document.createElement("p");
        detail.textContent = "Excluded observation \u00b7 " + entry.reason;
        rows.push(detail);
    }
    $("rows").replaceChildren(...rows);
    if (!rows.length) $("rows").textContent = "No damage findings";
}

function closePanel() {
    $("photo").hidden=false;
    $("legend").hidden=true;
    $("allDamage").setAttribute("aria-pressed","false");
    $("photo").removeAttribute("aria-busy");
}
async function loadBitmap(src) {
    const image=new Image();
    image.src=src;
    await image.decode();
    return image;
}
function drawDetail(canvas,photo,tile,full,masked,thumb=false) {
    const w=photo.naturalWidth,h=photo.naturalHeight;
    const tw=tile.image.naturalWidth, th=tile.image.naturalHeight;
    const pad=Math.max(24,Math.max(tw,th)*.22);
    let width=full?w:Math.min(w,tw+2*pad);
    let height=full?h:Math.min(h,th+2*pad);
    const ratio=thumb?1.5:1.65;
    if (!full) {
        width=Math.min(w,Math.max(width,height*ratio));
        height=Math.min(h,Math.max(height,width/ratio));
    }
    const left=Math.max(0,Math.min(w-width,tile.left+tw/2-width/2));
    const top=Math.max(0,Math.min(h-height,tile.top+th/2-height/2));
    const scale=thumb?Math.min(300/width,200/height):Math.min(1500/width,1200/height);
    canvas.width=thumb?300:Math.round(width*scale);
    canvas.height=thumb?200:Math.round(height*scale);
    const ctx=canvas.getContext("2d");
    ctx.fillStyle="#0c2635";
    ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.translate((canvas.width-width*scale)/2,(canvas.height-height*scale)/2);
    ctx.scale(scale,scale);
    ctx.beginPath();
    ctx.rect(0,0,width,height);
    ctx.clip();
    ctx.drawImage(photo,-left,-top);
    if (masked) {
        ctx.imageSmoothingEnabled=scale<2;
        ctx.drawImage(tile.image,tile.left-left,tile.top-top);
    }
}
async function showPanel() {
    const pid=$("panelSelect").value;
    if (!pid || !report) return;
    const token=++layerRequest;
    const label=$("panelSelect").selectedOptions[0].textContent;
    $("photo").setAttribute("aria-busy","true");
    $("selection").textContent="Loading damage on "+label+"...";
    try {
        const [tiles,photo]=await Promise.all([
            fetchJson(reportUrl()+"/panels/"+encodeURIComponent(pid)+"/tiles"),
            loadBitmap(report.original_url)
        ]);
        await Promise.all(tiles.map(async tile=>{
            tile.image=await loadBitmap("data:image/png;base64,"+tile.png);
        }));
        if (token!==layerRequest) return;
        let activeTile=tiles.find(tile=>tile.name===selected?.damage_type)||tiles[0];
        let full=false, masked=true;
        $("photo").hidden=true;
        $("legend").hidden=false;
        $("panelTitle").textContent=label;
        $("chips").replaceChildren();
        function update() {
            $("typeName").textContent=title(activeTile.name);
            $("maskToggle").textContent=masked?"Hide mask":"Show mask";
            $("maskToggle").setAttribute("aria-pressed",String(masked));
            $("zoomToggle").textContent=full?"Close-up":"Full photo";
            $("zoomToggle").setAttribute("aria-pressed",String(full));
            for (const button of $("chips").children)
                button.setAttribute("aria-pressed",String(button.dataset.kind===activeTile.name));
            $("detail").setAttribute("aria-label",label+" / "+title(activeTile.name)+(masked?" highlighted":" original"));
            drawDetail($("detail"),photo,activeTile,full,masked);
            const position = activeTile.name === "dislocation" ? " near " : " on ";
            $("selection").textContent=masked ? "Showing only "+title(activeTile.name)+position+label+"." : "Original photo with the mask hidden.";
        }
        for (const tile of tiles) {
            const button=document.createElement("button");
            button.dataset.kind=tile.name;
            const preview=document.createElement("canvas");
            preview.setAttribute("aria-hidden","true");
            drawDetail(preview,photo,tile,false,true,true);
            const caption=document.createElement("span"),dot=document.createElement("i");
            dot.style.backgroundColor=tile.color;
            caption.append(dot,document.createTextNode(title(tile.name)));
            button.append(preview,caption);
            button.onclick=()=>{
                activeTile=tile;
                masked=true;
                selected=findingForPart(pid, tile.name);
                render(report);
                update();
            };
            $("chips").append(button);
        }
        $("maskToggle").onclick=()=>{masked=!masked;update();};
        $("zoomToggle").onclick=()=>{full=!full;update();};
        update();
        $("allDamage").setAttribute("aria-pressed","true");
        for (const button of $("layers").querySelectorAll("button")) button.setAttribute("aria-pressed","false");
    } catch(err) {
        if(token===layerRequest) {
            closePanel();
            $("photo").src=report.original_url;
            $("selection").textContent=err.message;
        }
    } finally {
        if(token===layerRequest) $("photo").removeAttribute("aria-busy");
    }
}
function findingForPart(pid, damage) {
    for (const row of visibleRows(report.local)) {
        if (damage && row.damage_type !== damage) continue;
        if (row.seamGroup) {
            const member = row.members.find(m => m.assignment.part_id === pid);
            if (member) return member;
        }
        if (row.assignment.part_id === pid) return row;
    }
}

$("panelSelect").onchange=()=>{
    const pid=$("panelSelect").value;
    if (!pid) { resetSelection(); return; }
    selected=findingForPart(pid);
    render(report);
    showPanel();
};
$("allDamage").onclick=()=>{
    if (!$("panelSelect").value) {
        $("panelSelect").selectedIndex=1;
        $("panelSelect").onchange();
    } else showPanel();
};
async function showLayer(layer) {
    closePanel();
    const request = ++layerRequest;
    if (!report) return;
    $("photo").removeAttribute("aria-busy");
    if (layer === "original") {
        $("photo").src = report.original_url;
        $("selection").textContent=guide;
    } else if (layer === "model-comparison") {
        $("selection").textContent = "Preparing the model comparison...";
        $("photo").setAttribute("aria-busy", "true");
        try {
            const response = await fetch(reportUrl() + "/model-comparison");
            if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                throw Error(body.detail?.message || "The model comparison could not be loaded.");
            }
            const data = await response.blob();
            if (request !== layerRequest) return;
            const blob = URL.createObjectURL(data);
            $("photo").addEventListener("load", () => URL.revokeObjectURL(blob), {once:true});
            $("photo").src = blob;
            $("selection").textContent = "Pink shows shared pixels. Cyan shows Swin-L only. Part and damage labels are model predictions.";
        } catch (err) {
            if (request === layerRequest) $("selection").textContent = err.message;
            return;
        } finally {
            if (request === layerRequest) $("photo").removeAttribute("aria-busy");
        }
    }
    else if (selected) {
        $("selection").textContent=selected.assignment.share===null ? "Overlap unavailable" :
            (selected.assignment.share*100).toFixed(1)+"% overlap with "+title(selected.assignment.name)+
            " / Part confidence "+selected.assignment.confidence;
        if (selected.reason) $("selection").textContent+=" / "+title(selected.reason);
        const seam = seamSelection(selected);
        if (seam && layer !== "intersection") $("selection").textContent = seam;
        const query = new URLSearchParams({layer});
        if (selected.members) query.set("grouped","true");
        if (report.selected_attempt_id) query.set("attempt_id",report.selected_attempt_id);
        $("photo").setAttribute("aria-busy","true");
        const response = await fetch(reportUrl() + "/findings/" + encodeURIComponent(selected.id) + "/image?" + query);
        if (request!==layerRequest) return;
        $("photo").removeAttribute("aria-busy");
        if (response.status === 204) {
            $("selection").textContent = layer === "intersection"
                ? (seam ? "No direct mask overlap. " + seam : "Overlap unavailable")
                : "Layer unavailable";
            return;
        }
        if (!response.ok) throw Error("The selected layer could not be loaded");
        const data = await response.blob();
        if (request!==layerRequest) return;
        const blob = URL.createObjectURL(data);
        $("photo").addEventListener("load", () => URL.revokeObjectURL(blob), {once:true});
        $("photo").src = blob;
    }
    for (const button of $("layers").querySelectorAll("button")) {
        button.setAttribute("aria-pressed", String(button.dataset.layer === layer));
    }
}
async function follow(result, token) {
    const groups = await fetchJson(
        "/v3/inspections/" + result.inspection_id + "/groups", {cache: "no-store"}
    ).catch(() => ({}));
    if (generation !== token) return;
    groupMap = groups;
    $("rawMasks").checked = false;
    render(result);
    status("Local findings ready");
}

async function inspectPhoto(file) {
    const token = ++generation;
    try {
        status("Inspecting photo");
        $("inspectLocal").disabled = true;
        selected = null;
        $("selection").textContent = guide;
        ++layerRequest;
        closePanel();
        $("photo").removeAttribute("src");
        const body = new FormData();
        body.set("file", file);
        const result = await fetchJson("/v3/inspections", {
            method: "POST", headers: {"X-Serein-CSRF": csrf}, body
        });
        if (generation !== token) return;
        history.replaceState(null, "", "/serein/compare?inspection=" + result.inspection_id);
        await follow(result, token);
    } catch (err) {
        status(err.message, true);
    } finally {
        $("inspectLocal").disabled = false;
    }
}

async function enter(session) {
    csrf = session.csrf;
    $("login").reset();
    $("signIn").hidden = true;
    $("controls").hidden = false;
    status("");
    if (validId(inspectionFromLink)) {
        await follow(await fetchJson("/v3/inspections/" + inspectionFromLink), ++generation);
    }
}
$("login").onsubmit = async event => {
    event.preventDefault();
    const key = new FormData(event.currentTarget).get("key");
    try {
        const session = await fetchJson("/v3/session", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({key})});
        await enter(session);
    } catch (err) {status(err.message, true);}
};
async function restoreSession() {
    const response = await fetch("/v3/session",{cache:"no-store"});
    if (response.ok && !$("signIn").hidden) await enter(await response.json());
}
restoreSession().catch(err => status(err.message,true));

upload.onsubmit = async event => {
    event.preventDefault();
    const file = upload.file.files[0];
    if (file) await inspectPhoto(file);
    else upload.file.click();
};
function resetSelection() {
    if (!report) return;
    selected = null;
    $("selection").textContent = guide;
    showLayer("original");
    render(report);
}
$("rawMasks").onchange = resetSelection;
$("layers").onclick = event => {
    const mode = event.target.dataset.layer;
    if (!mode) return;
    if (mode!=="original" && mode!=="model-comparison" && (!selected || (mode!=="damage" && !selected.assignment.part_id))) {
        const button = $("rows").querySelector(mode==="damage" ? "button" : 'button[data-assigned=true]');
        if (button) { button.dataset.mode=mode; button.click(); }
        return;
    }
    showLayer(mode).catch(err => status(err.message,true));
};
$("photo").onclick = async event => {
    const image = $("photo"), rect=image.getBoundingClientRect();
    if (!report || !image.naturalWidth || $("layers").querySelector('[data-layer="model-comparison"][aria-pressed="true"]')) return;
    const scale=Math.min(rect.width/image.naturalWidth,rect.height/image.naturalHeight);
    const x=Math.floor((event.clientX-rect.left-rect.width/2)/scale+image.naturalWidth/2);
    const y=Math.floor((event.clientY-rect.top-rect.height/2)/scale+image.naturalHeight/2);
    if (x<0 || y<0 || x>=image.naturalWidth || y>=image.naturalHeight) return;
    const token=++layerRequest;
    $("photo").removeAttribute("aria-busy");
    $("selection").textContent="Finding the panel...";
    try {
        const hit=await fetchJson(reportUrl()+"/pick?x="+x+"&y="+y);
        if(token!==layerRequest) return;
        const buttons=Array.from($("rows").querySelectorAll("button[data-ids]"));
        for(const id of hit.ids) {
            const button=buttons.find(b=>b.dataset.ids.split(",").includes(id));
            if(button) { button.dataset.mode=$("legend").hidden ? "part" : "panel"; button.click(); return; }
        }
        $("selection").textContent="No affected panel here. Click a damaged part or select a finding.";
    } catch(err) { if (token===layerRequest) $("selection").textContent=err.message; }
};
