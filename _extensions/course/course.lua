-- Course shortcodes. No page of the course contains a full address of the
-- repository, the website or a video: all addresses are built here from the
-- active Quarto profile (`course:` block) and from media/videos.yml.
--
--   {{< notebook notebooks/m1/M1L4.ipynb >}}  Colab, Binder, download, local
--   {{< lecture m1-1-4-1 >}}                   video player, captions, transcript, archive
--   {{< practice m1-l1-4 >}}                   practice questions from assessment/practice/<key>.yml

local function project_dir()
  if quarto.project and quarto.project.directory then
    return quarto.project.directory
  end
  return "."
end

local function exists(rel)
  local f = io.open(project_dir() .. "/" .. rel, "r")
  if f then f:close() return true end
  return false
end

local function read_yaml(rel)
  local f = io.open(project_dir() .. "/" .. rel, "r")
  if not f then return nil end
  local text = f:read("a")
  f:close()
  -- Pandoc parses a YAML metadata block; strings become Markdown inlines.
  return pandoc.read("---\n" .. text .. "\n---\n", "markdown").meta
end

local function str(x)
  if x == nil then return "" end
  return pandoc.utils.stringify(x)
end

local function cfg(meta, key)
  local c = meta["course"]
  if c == nil or c[key] == nil then
    error("course shortcode: missing 'course." .. key .. "' in the active Quarto profile")
  end
  return str(c[key])
end

local function note(text, class)
  return pandoc.Div({pandoc.Para(pandoc.Inlines(text))}, pandoc.Attr("", {class or "course-placeholder"}))
end

local function md(s)
  return pandoc.read(s, "markdown").blocks
end

-- Address of a file of this website, relative to the page being rendered.
local function site_path(rel)
  local offset = quarto.project and quarto.project.offset or "."
  return offset .. "/" .. rel
end

-- notebook -----------------------------------------------------------------
local function notebook(args, kwargs, meta)
  local path = str(args[1])
  if not exists(path) then
    return note({
      pandoc.Strong("Notebook in preparation."),
      pandoc.Space(),
      pandoc.Str("The tasks below describe what the notebook will contain. It will open in Google Colab, in Binder, or in a local installation.")
    })
  end
  local owner, repo, rel = cfg(meta, "gh-owner"), cfg(meta, "gh-repo"), cfg(meta, "release")
  local colab = "https://colab.research.google.com/github/" .. owner .. "/" .. repo .. "/blob/" .. rel .. "/" .. path
  -- Binder's "git" address, not "gh": the latter depends on the GitHub API limit that all
  -- users of mybinder.org share, and then fails with "503: GitHub API rate limit exceeded".
  local binder = cfg(meta, "binder-host") .. "/v2/git/https%3A%2F%2Fgithub.com%2F" .. owner .. "%2F" .. repo ..
    "/" .. rel .. "?labpath=" .. path
  local file = path:match("[^/]+$")
  -- The file is served by this website: the `download` attribute works only on the same site.
  -- On another site the browser would show the content of the notebook as text.
  local blocks = {
    pandoc.RawBlock("html", '<p><a class="btn btn-primary course-btn" href="' .. colab .. '" target="_blank" rel="noopener">Open in Google Colab<span class="visually-hidden"> (opens in a new tab)</span></a> ' ..
      '<a class="btn btn-outline-primary course-btn" href="' .. binder .. '" target="_blank" rel="noopener">Open in Binder (no account needed)<span class="visually-hidden"> (opens in a new tab)</span></a> ' ..
      '<a class="btn btn-outline-primary course-btn" href="' .. site_path(path) .. '" download="' .. file .. '">Download the notebook</a></p>')
  }
  for _, b in ipairs(md(
    "**Which button?** If you are new to notebooks, choose Google Colab. Colab and Binder open in a new tab, so this page stays open. Binder can take several minutes to start; if it reports an error, try again later or use Colab. " ..
    "The download saves the file `" .. file .. "`, which does not open with a double click: you need Jupyter on your computer. " ..
    "Start Jupyter as described in [Setup: local installation](/setup/local.qmd), find the file in its file list, and open it there.")) do
    table.insert(blocks, b)
  end
  return pandoc.Div(blocks, pandoc.Attr("", {"course-notebook"}))
end

-- lecture ------------------------------------------------------------------
local function esc(s)
  return (s:gsub("&", "&amp;"):gsub('"', "&quot;"):gsub("<", "&lt;"):gsub(">", "&gt;"))
end

-- `mp4` in media/videos.yml is "<release tag>/<file>" (an asset of a release of the
-- course repository) or a full address on another file server.
local function mp4_url(mp4, meta)
  if mp4:match("^https?://") then return mp4 end
  return "https://github.com/" .. cfg(meta, "gh-owner") .. "/" .. cfg(meta, "gh-repo") ..
    "/releases/download/" .. mp4
end

-- HTML5 player. preload="none": no request to the file server before the visitor
-- presses play; captions and the poster image come from this website.
local function player(key, v, mp4, meta)
  local title = esc(str(v["title"]))
  local url = esc(mp4_url(mp4, meta))
  local poster, captions = "media/posters/" .. key .. ".jpg", str(v["captions"])
  local html = '<video controls playsinline preload="none" width="1920" height="1080"' ..
    ' aria-label="Video ' .. title .. '"'
  if exists(poster) then html = html .. ' poster="' .. site_path(poster) .. '"' end
  html = html .. '>\n<source src="' .. url .. '" type="video/mp4">\n'
  if captions ~= "" and exists(captions) then
    html = html .. '<track kind="captions" srclang="en" label="English" src="' ..
      site_path(captions) .. '">\n'
  end
  return pandoc.RawBlock("html", html ..
    'Your browser cannot play this video. <a href="' .. url .. '">Download the file (MP4)</a>.\n</video>')
end

local function lecture(args, kwargs, meta)
  local key = str(args[1])
  local reg = read_yaml("media/videos.yml")
  local v = reg and reg["videos"] and reg["videos"][key]
  if v == nil then
    error("lecture shortcode: '" .. key .. "' not found in media/videos.yml")
  end
  local title, mins, yt, doi = str(v["title"]), str(v["minutes"]), str(v["youtube"]), str(v["doi"])
  local mp4 = str(v["mp4"])
  local blocks = {}
  local tr = str(v["transcript"])
  local has_tr = tr ~= "" and exists(tr)
  if mp4 ~= "" then
    table.insert(blocks, player(key, v, mp4, meta))
  elseif yt == "" then
    local msg = has_tr
      and ("Video " .. title .. ", about " .. mins .. " minutes, will be published here. Its transcript is available below.")
      or ("Video " .. title .. ", about " .. mins .. " minutes. The transcript will be published on this page together with the video.")
    table.insert(blocks, note({
      pandoc.Strong("Video in production."), pandoc.Space(), pandoc.Str(msg)
    }))
  else
    -- Click-to-load facade: no request to the video service before the click.
    -- Without JavaScript the link opens the player directly.
    local embed = "https://www.youtube-nocookie.com/embed/" .. yt .. "?autoplay=1"
    table.insert(blocks, pandoc.RawBlock("html",
      '<div class="video-facade" data-embed="' .. embed .. '" data-title="' .. title .. '">' ..
      '<a href="' .. embed .. '">Play video: ' .. title .. ' (' .. mins .. ' min). ' ..
      'The player is loaded from YouTube only after you click.</a></div>'))
  end
  local links = {}
  if has_tr then
    table.insert(blocks, pandoc.RawBlock("html", '<details class="transcript"><summary>Transcript</summary>'))
    local f = io.open(project_dir() .. "/" .. tr, "r")
    local text = f:read("a"); f:close()
    -- The transcript file starts with the video title as a level-1 heading; the lesson
    -- page already shows the title above the video, and a second <h1> would break the
    -- heading hierarchy (CLAUDE.md 7.3). Drop it.
    for i, b in ipairs(md(text)) do
      if not (i == 1 and b.t == "Header" and b.level == 1) then table.insert(blocks, b) end
    end
    table.insert(blocks, pandoc.RawBlock("html", '</details>'))
  end
  if doi ~= "" then
    for _, b in ipairs(md("Archived copy: [doi:" .. doi .. "](https://doi.org/" .. doi .. ")")) do
      table.insert(blocks, b)
    end
  end
  return pandoc.Div(blocks, pandoc.Attr("", {"course-video"}))
end

-- practice -----------------------------------------------------------------
local letters = {"A", "B", "C", "D", "E", "F"}

local function practice(args, kwargs, meta)
  local key = str(args[1])
  local rel = "assessment/practice/" .. key .. ".yml"
  local data = read_yaml(rel)
  if data == nil or data["questions"] == nil then
    return note({pandoc.Strong("Practice questions in preparation."), pandoc.Space(),
      pandoc.Str("The questions for this lesson will appear here.")})
  end
  local blocks = {}
  for i, q in ipairs(data["questions"]) do
    local stem = pandoc.Inlines({pandoc.Strong("Question " .. i .. "."), pandoc.Space()})
    stem:extend(q["stem"])
    table.insert(blocks, pandoc.Para(stem))
    local items, fb = {}, {}
    for j, o in ipairs(q["options"]) do
      local item = pandoc.Inlines({pandoc.Strong(letters[j] .. "."), pandoc.Space()})
      item:extend(o["text"])
      table.insert(items, {pandoc.Plain(item)})
      local correct = o["correct"] == true
      local f = pandoc.Inlines({pandoc.Strong(letters[j] .. (correct and " (correct)." or ".")), pandoc.Space()})
      f:extend(o["feedback"])
      table.insert(fb, {pandoc.Plain(f)})
    end
    table.insert(blocks, pandoc.BulletList(items))
    table.insert(blocks, pandoc.RawBlock("html", '<details class="cyu"><summary>Show answer and feedback</summary>'))
    table.insert(blocks, pandoc.BulletList(fb))
    table.insert(blocks, pandoc.RawBlock("html", '</details>'))
  end
  return pandoc.Div(blocks, pandoc.Attr("", {"course-practice"}))
end

return {
  ["notebook"] = notebook,
  ["lecture"] = lecture,
  ["practice"] = practice,
}
