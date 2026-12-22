"use strict";
const $ = id => document.getElementById(id);
const upload = $("upload");
let report, selected, csrf, pendingPreview, generation = 0;
const query = new URLSearchParams(location.search);
const inspectionFromLink = query.get("inspection");
const photoFromLink = query.get("photo");
const sourceFromLink = query.get("source");
const validId = id => /^[a-f0-9]{32}$/.test(id || "");
const guide = "Click an affected panel in the photo or select a finding.";
const active = value => ["queued", "running"].includes(value?.review_status);
const title = text => (text || "").replaceAll("_", " ");
const partLabel = a => (["left", "right"].includes(a.side) ? a.side + " " : "") + title(a.name);

function seamSelection(row) {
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
    const groups = groupMap[$("view").value] || [];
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
    $("view").options[1].disabled = !value.comparison;
    if (!value.comparison) $("view").value = "local";
    const shown = value[$("view").value];
    for (const button of $("layers").querySelectorAll("button:not([data-layer=original])")) {
        button.disabled = !shown.findings.some(r => button.dataset.layer==="damage" || r.assignment.part_id);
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
        const verdict = {mixed:"Mixed reviews",confirmed:"Luna confirmed",disputed:"Luna disagrees",
            inconclusive:"Luna inconclusive",note:"Luna note",unreviewed:row.reason==="budget" ?
                "Kept local" : "Luna verdict unavailable"}[row.review];
        const note = $("view").value === "comparison" && verdict ? " \u00b7 " + verdict :
            row.assignment.source === "luna" ? " \u00b7 Assigned by Luna (Medium)" :
            row.ownership_state === "edge_supported" ? " \u00b7 Edge-supported" : "";
        pick.textContent = row.seamGroup
            ? "Dislocation \u00b7 " + row.members.length + " linked parts \u00b7 " + row.damage_confidence + note
            : name + " \u00b7 " + title(row.damage_type) + " \u00b7 " + row.damage_confidence + note;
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
    $("attempts").replaceChildren(...value.attempts.map(attempt => {
        const button = document.createElement("button");
        const charge = attempt.billing?.confirmed;
        button.textContent = new Date(attempt.created_at).toLocaleString() + " \u00b7 " + title(attempt.state) +
            (charge ? " \u00b7 " + charge.amount + " " + charge.currency :
                attempt.billing ? " \u00b7 Charge unconfirmed" : "");
        if (attempt.billing?.estimate) button.textContent += " \u00b7 Estimate " +
            attempt.billing.estimate.amount + " " + attempt.billing.estimate.currency;
        button.onclick = async () => {
            try {
                selected = null;
                $("photo").src = report.original_url;
                const result = await fetchJson(reviewUrl(report.inspection_id,attempt.id),{cache:"no-store"});
                await follow(result,++generation);
            } catch (err) {status(err.message, true);}
        };
        return button;
    }));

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
    for (const row of visibleRows(report[$("view").value])) {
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
    if (!pid) { $("view").onchange(); return; }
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
    if (layer === "original") {
        $("photo").src = report.original_url;
        $("selection").textContent=guide;
    }
    else if (selected) {
        $("selection").textContent=selected.assignment.share===null ? "Overlap unavailable" :
            (selected.assignment.share*100).toFixed(1)+"% overlap with "+title(selected.assignment.name)+
            " / Part confidence "+selected.assignment.confidence;
        if (selected.reason) $("selection").textContent+=" / "+title(selected.reason);
        const seam = seamSelection(selected);
        if (seam && layer !== "intersection") $("selection").textContent = seam;
        const query = new URLSearchParams({layer,view:$("view").value});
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
function reviewUrl(inspection, attempt) {
    const path = "/v3/inspections/" + encodeURIComponent(inspection);
    return attempt ? path + "?attempt_id=" + encodeURIComponent(attempt) : path;
}

function reviewMessage(result) {
    if (result.comparison) {
        const counts = result.comparison.findings.reduce((tally,row) => {
            const key = row.review === "unreviewed" && row.reason === "budget" ? "local" : row.review;
            tally[key] = (tally[key] || 0) + 1;
            return tally;
        },{});
        const summary = Object.entries({
            confirmed:"confirmed",disputed:"flagged",inconclusive:"inconclusive",
            note:"with notes",local:"kept local",unreviewed:"without a verdict"
        }).filter(([key]) => counts[key]).map(([key,label]) => counts[key] + " " + label);
        return ["Luna finished",...summary].join(" \u00b7 ");
    }
    const messages = {
        local_only:"Local findings ready",
        preview_required:"Local findings ready. Run Luna to preview the review.",
        no_eligible_damage:"No damage findings for Luna to review",
        external_review_disabled:"Luna review is disabled",
        incomplete_answers:"Luna returned no usable verdicts. Your local findings are available.",
        unreadable_review:"Luna returned an incomplete response. Your local findings are available.",
        transport_unknown:"The provider outcome could not be confirmed. Check the review history for billing.",
        provider_error:"OpenAI returned an error. Your local findings are available.",
        provider_limited:"OpenAI is rate limiting reviews. Your local findings are available."
    };
    return messages[result.reason] || title(result.reason || result.review_status);
}

async function follow(result, token, showComparison=true) {
    if (generation !== token) return;
    $("checkLuna").hidden = true;
    const groupsFor = async doc => {
        const suffix = doc.selected_attempt_id ? "?attempt_id="+encodeURIComponent(doc.selected_attempt_id) : "";
        try {return await fetchJson("/v3/inspections/"+doc.inspection_id+"/groups"+suffix,{cache:"no-store"});}
        catch {return {};}
    };
    const groups = await groupsFor(result);
    if (generation!==token) return;
    groupMap = groups;
    $("rawMasks").checked = false;
    render(result);
    const url = reviewUrl(result.inspection_id,result.selected_attempt_id);
    const started = Date.parse(result.attempts.find(a => a.id === result.selected_attempt_id)?.created_at) || Date.now();
    const deadline = Date.now() + 120000;
    let failures = 0;
    while (active(result) && generation === token && Date.now() < deadline) {
        const seconds = Math.max(0,Math.floor((Date.now()-started)/1000));
        const activity = result.review_status==="queued" ? "Luna review queued" : "Luna reviewing";
        status((failures ? "Reconnecting to check Luna" : activity) + " \u00b7 " + seconds + " s");
        await new Promise(resolve => setTimeout(resolve,failures ? 2000 : 1000));
        if (generation !== token) return;
        try {
            const latest = await fetchJson(url,{cache:"no-store",signal:AbortSignal.timeout(7000)});
            if (generation !== token) return;
            if (latest.review_status !== result.review_status) {
                const nextGroups = await groupsFor(latest);
                if (generation!==token) return;
                groupMap = nextGroups;
                render(latest);
            }
            result = latest;
            failures = 0;
        } catch (err) {
            if (generation !== token) return;
            if (err.httpStatus === 401 || err.httpStatus === 403) {
                status("Sign in again to check this Luna review.",true);
                $("signIn").hidden = false;
                return;
            }
            failures += 1;
        }
    }
    if (generation !== token) return;
    if (active(result)) {
        status("The Luna result is taking longer than expected. Check the existing review below.");
        $("checkLuna").hidden = false;
        return;
    }
    if (showComparison && result.comparison) {
        $("view").value = "comparison";
        $("view").onchange();
    }
    status(reviewMessage(result));
}
$("checkLuna").onclick = async () => {
    if (!report) return;
    const token = ++generation;
    try {
        await follow(await fetchJson(reviewUrl(report.inspection_id,report.selected_attempt_id),
                                    {cache:"no-store",signal:AbortSignal.timeout(7000)}),token);
    } catch (err) { status(err.message,true); }
};
async function inspectPhoto(file, preview, settings={}) {
    const token = ++generation;
    try {
        status("Inspecting photo");
        $("runLuna").disabled = $("inspectLocal").disabled = true;
        if ($("lunaDialog").open) $("lunaDialog").close();
        selected = null;
        $("selection").textContent = guide;
        ++layerRequest; closePanel();
        $("photo").removeAttribute("src");
        const body = new FormData();
        body.set("file",file);
        body.set("review_mode",preview ? "auto" : "local");
        for (const [name, value] of Object.entries(settings)) body.set(name,value);
        const result = await fetchJson("/v3/inspections",{method:"POST",headers:{"X-Serein-CSRF":csrf},body});
        if (generation !== token) return;
        history.replaceState(null,"","/serein/compare?inspection=" + result.inspection_id);
        await follow(result,token,preview);
        if (preview && generation === token) await openPreview();
    } catch (err) {
        status(err.message,true);
    } finally {
        $("runLuna").disabled = $("inspectLocal").disabled = false;
    }
}

async function enter(session) {
    csrf = session.csrf;
    document.documentElement.classList.toggle("lan-guest", Boolean(session.guest));
    if (session.guest) $("notice").textContent = "Upload a photo to inspect it locally.";
    $("login").reset();
    $("signIn").hidden = true;
    $("controls").hidden = false;
    status("");
    if (validId(inspectionFromLink)) {
        await follow(await fetchJson("/v3/inspections/" + inspectionFromLink), ++generation);
    } else if (!session.guest && (validId(photoFromLink) || validId(sourceFromLink))) {
        let file,settings;
        if (validId(photoFromLink)) {
            const pending = await lunaPhoto.takePhoto(photoFromLink);
            if (!pending) {
                status("Choose the photo again to open its Luna preview.");
                return;
            }
            ({photo:file,settings}=pending);
        } else {
            const base = "/inspections/" + sourceFromLink;
            const record = await fetchJson(base);
            const response = await fetch(base + "/image/original");
            if (!response.ok) throw Error("Could not open this saved photo. Choose a photo to review.");
            file = new File([await response.blob()],record.name || "vehicle.jpg");
            settings = Object.fromEntries(Object.entries({parts_conf:record.parts_threshold,
                damage_conf:record.damage_threshold}).filter(([,value])=>value!=null));
        }
        const uploadFiles = new DataTransfer();
        uploadFiles.items.add(file);
        upload.file.files = uploadFiles.files;
        await inspectPhoto(file,true,settings);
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
    const runLuna = event.submitter?.id === "runLuna";
    if (file) {
        await inspectPhoto(file,runLuna);
        return;
    }
    if (runLuna && report) {
        await openPreview().catch(err => status(err.message,true));
        return;
    }
    upload.file.click();
};
$("rawMasks").onchange = () => $("view").onchange();
$("view").onchange = () => {
    selected = null;
    $("selection").textContent = guide;
    showLayer("original");
    render(report);
};
$("layers").onclick = event => {
    const mode = event.target.dataset.layer;
    if (!mode) return;
    if (mode!=="original" && (!selected || (mode!=="damage" && !selected.assignment.part_id))) {
        const button = $("rows").querySelector(mode==="damage" ? "button" : 'button[data-assigned=true]');
        if (button) { button.dataset.mode=mode; button.click(); }
        return;
    }
    showLayer(mode).catch(err => status(err.message,true));
};
$("photo").onclick = async event => {
    const image = $("photo"), rect=image.getBoundingClientRect();
    if (!report || !image.naturalWidth) return;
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
async function openPreview() {
    if (!report || active(report) || $("lunaDialog").open) return;
    if (!(report.local.findings.length || report.local.joints.length)) {
        status("There are no damage findings for Luna to review.");
        return;
    }
    const inspection = report.inspection_id;
    $("runLuna").disabled = true;
    try {
        const preview = await fetchJson(reportUrl() + "/luna-preview", {cache:"no-store"});
        if (report.inspection_id !== inspection) return;
        pendingPreview = {preview, inspection};
        $("lunaSheet").src = preview.image;
        $("lunaEstimate").textContent = preview.width + " ? " + preview.height + " px ? " +
            preview.model + " ? " + preview.effort + " reasoning ? about $" +
            preview.estimate.usd_at_output_limit + " at the output limit";
        $("lunaApproval").textContent = preview.send_enabled ?
            "Approving sends this one image and the listed questions to OpenAI." :
            "Paid Luna review is disabled. You can still inspect this preview.";
        const items = preview.targets.map(question => {
            const item = document.createElement("li");
            item.textContent = question.target_id + " ? " + title(question.kind) + " ? " +
                [title(question.part_code),title(question.damage_type)].filter(Boolean).join(" / ");
            return item;
        });
        $("lunaQuestions").replaceChildren(...items);
        if (preview.omitted_questions) {
            const item = document.createElement("li");
            item.textContent = preview.omitted_questions + " other checks stay local";
            $("lunaQuestions").append(item);
        }
        $("lunaSend").disabled = !preview.send_enabled;
        $("lunaDialog").showModal();
    } finally {
        if (report.inspection_id === inspection) $("runLuna").disabled = false;
    }
}
$("lunaDialog").addEventListener("close",() => { pendingPreview = null; });
$("lunaSend").onclick = async () => {
    const current = pendingPreview;
    if (!current?.preview.send_enabled || current.inspection !== report?.inspection_id) return;
    const token = ++generation;
    $("lunaSend").disabled = true;
    try {
        const result = await fetchJson(reportUrl()+"/luna-preview",{method:"POST",headers:{
            "Content-Type":"application/json","X-Serein-CSRF":csrf
        },body:JSON.stringify({preview_id:current.preview.preview_id})});
        $("lunaDialog").close();
        await follow(result,token);
    } catch (err) {
        $("lunaApproval").textContent = err.message;
        if (pendingPreview === current) $("lunaSend").disabled = false;
    }
};
