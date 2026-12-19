"use strict";
const $ = (id) => document.getElementById(id);
const slides = [
  ["ruby.png", "Input image", "Crimson dragon bust with gold horns, the original reference"],
  ["clay.png", "TripoSG mesh", "Neutral clay render of the TripoSG sculpture"],
  ["projected.png", "Projected photo", "Original photo colors baked onto the TripoSG mesh"],
  ["studio.png", "Blender finish", "TripoSG sculpture with red lacquer and brass materials in Blender"],
];
const tabs = [...$("slides").children];
tabs.forEach((button, index) => button.onclick = () => {
  tabs.forEach((tab) => tab.setAttribute("aria-pressed", tab === button));
  const [file, label, description] = slides[index];
  $("feature").src = "assets/" + file;
  $("feature").classList.toggle("clay", index === 1 || index === 2);
  $("feature").alt = description;
  $("caption").textContent = "Ruby Drake / " + label;
});
$("client").onchange = () => {
  $("client-code").textContent = "drakemesh agent-config " + $("client").value;
};
for (const button of document.querySelectorAll(".copy")) {
  const original = button.innerHTML;
  button.onclick = async () => {
    const pre = button.parentElement.nextElementSibling;
    try {
      await navigator.clipboard.writeText(pre.textContent);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(pre);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      button.textContent = "Selected";
    }
    setTimeout(() => button.innerHTML = original, 1600);
  };
}

// Minimal WebGL viewer for the shipped single, untransformed TripoSG primitive.
// No third-party scripts. Only fetch the full mesh after the visitor requests it.
async function loadMesh() {
  const canvas = $("mesh");
  const gl = canvas.getContext("webgl2", {antialias: true, alpha: false});
  if (!gl) throw Error("WebGL 2 unavailable");
  const response = await fetch("assets/ruby-drake.glb");
  if (!response.ok) throw Error("Could not fetch mesh");
  const bytes = await response.arrayBuffer();
  const size = new DataView(bytes).getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, size)));
  const primitive = json.meshes[0].primitives[0];
  const program = gl.createProgram();
  function shader(type, source) {
    const part = gl.createShader(type);
    gl.shaderSource(part, source);
    gl.compileShader(part);
    if (!gl.getShaderParameter(part, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(part));
    gl.attachShader(program, part);
  }
  shader(gl.VERTEX_SHADER, `#version 300 es
    layout(location=0) in vec3 position;
    layout(location=1) in vec3 normal;
    out vec3 n;
    uniform vec2 angle;
    void main(){
      vec2 c=cos(angle), s=sin(angle);
      mat3 rot=mat3(1.,0.,0., 0.,c.y,s.y, 0.,-s.y,c.y) *
               mat3(c.x,0.,-s.x, 0.,1.,0., s.x,0.,c.x);
      n=rot*normal;
      gl_Position=vec4((rot*position)*vec3(.78,.78,-.5),1.);
    }`);
  shader(gl.FRAGMENT_SHADER, `#version 300 es
    precision highp float;
    in vec3 n;
    out vec4 color;
    void main(){
      vec3 N=normalize(n);
      float key=max(dot(N,normalize(vec3(-.55,.75,.6))),0.);
      float edge=pow(1.-abs(N.z),3.);
      vec3 light=vec3(.23,.22,.23)+key*vec3(.77,.73,.68)
        +edge*vec3(.45,.26,.2)+max(N.x,0.)*vec3(.16,.17,.22);
      color=vec4(light,1.);
    }`);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  function buffer(index, target) {
    const accessor = json.accessors[index];
    const view = json.bufferViews[accessor.bufferView];
    gl.bindBuffer(target, gl.createBuffer());
    gl.bufferData(target, new Uint8Array(bytes, size + 28 + (view.byteOffset || 0), view.byteLength), gl.STATIC_DRAW);
    return accessor;
  }
  ["POSITION", "NORMAL"].forEach((name, location) => {
    const acc = buffer(primitive.attributes[name], gl.ARRAY_BUFFER);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, 3, acc.componentType, false, 0, acc.byteOffset || 0);
  });
  const indices = buffer(primitive.indices, gl.ELEMENT_ARRAY_BUFFER);
  const angle = gl.getUniformLocation(program, "angle");
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(.055, .055, .063, 1);
  let x = .3, y = .12, drag = null, pending = false;
  function draw() {
    pending = false;
    const side = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
    if (canvas.width !== side || canvas.height !== side) canvas.width = canvas.height = side;
    gl.viewport(0, 0, side, side);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform2f(angle, x, y);
    gl.drawElements(gl.TRIANGLES, indices.count, indices.componentType, indices.byteOffset || 0);
  }
  function rotate(dx, dy) {
    x += dx;
    y = Math.max(-1.57, Math.min(1.57, y + dy));
    if (!pending) requestAnimationFrame(draw);
    pending = true;
  }
  canvas.onpointerdown = e => {
    canvas.setPointerCapture(e.pointerId);
    drag = [e.clientX, e.clientY];
  };
  canvas.onpointermove = e => {
    if (!drag) return;
    rotate((e.clientX - drag[0]) * .012, (e.clientY - drag[1]) * .012);
    drag = [e.clientX, e.clientY];
  };
  canvas.onlostpointercapture = () => drag = null;
  canvas.onkeydown = e => {
    const delta = {ArrowLeft:[-.2,0], ArrowRight:[.2,0], ArrowUp:[0,-.2], ArrowDown:[0,.2]}[e.key];
    if (delta) { e.preventDefault(); rotate(...delta); }
  };
  $("poster").hidden = $("load").hidden = true;
  canvas.hidden = false;
  $("hint").textContent = "Drag or use arrow keys to rotate";
  new ResizeObserver(draw).observe(canvas);
  draw();
  canvas.focus({preventScroll: true});
}
$("load").onclick = async () => {
  $("load").disabled = true;
  $("load").textContent = "Loading…";
  try { await loadMesh(); }
  catch (error) {
    console.warn(error);
    $("load").hidden = true;
    $("hint").textContent = "3D unavailable · Download the GLB";
  }
};
