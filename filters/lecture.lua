-- Подготовка Markdown-файлов курса к сборке сайта (запускается до обработки Quarto).
-- 1. Если в документе нет title, ведущие заголовки первого уровня становятся
--    заголовком страницы (исходные .md остаются пригодными и для pandoc).
-- 2. Если рядом с лекцией лежит примеры.py, в начало страницы добавляется
--    ссылка на скачивание.
-- 3. На странице лабораторной работы — где взять заготовку и окружение.
-- 4. В ноутбуке (формат ipynb) относительные ссылки заменяются абсолютными
--    ссылками на сайт: скачанный ноутбук живёт отдельно от сайта.

local SITE = "https://soloviev56.github.io/quantinf/"

local function file_exists(path)
  local f = io.open(path, "r")
  if f then f:close() return true end
  return false
end

local function is_ipynb()
  return quarto.doc.is_format("ipynb")
end

-- каталог документа относительно корня проекта ("Лекции/Часть_I/I.02_…")
local function doc_dir()
  local dir = pandoc.path.directory(quarto.doc.input_file)
  local root = quarto.project.directory
  if root == nil then return "" end
  local rel = pandoc.path.make_relative(dir, root)
  if rel == "." then return "" end
  return rel
end

-- относительная ссылка -> абсолютный адрес на сайте (.qmd/.md -> .html)
local function site_url(target)
  if target:match("^%a[%w+.-]*:") or target:match("^#") or target:match("^/") then
    return nil
  end
  local path, frag = target:match("^([^#]*)(#?.*)$")
  local parts = {}
  local base = doc_dir()
  local joined = (base ~= "" and (base .. "/") or "") .. path
  for seg in joined:gmatch("[^/]+") do
    if seg == ".." then
      table.remove(parts)
    elseif seg ~= "." then
      table.insert(parts, seg)
    end
  end
  local url = table.concat(parts, "/")
  url = url:gsub("%.qmd$", ".html"):gsub("%.md$", ".html")
  return SITE .. url .. frag
end

local function page_url()
  local name = pandoc.path.filename(quarto.doc.input_file)
  return site_url(name)
end

local function Pandoc(doc)
  if not doc.meta.title then
    local parts = {}
    while #doc.blocks > 0 and doc.blocks[1].t == "Header" and doc.blocks[1].level == 1 do
      table.insert(parts, doc.blocks[1].content)
      doc.blocks:remove(1)
    end
    if #parts > 0 then
      local title = pandoc.Inlines({})
      for i, p in ipairs(parts) do
        if i > 1 then title:insert(pandoc.Space()) end
        title:extend(p)
      end
      doc.meta.title = title
      doc.meta.pagetitle = pandoc.utils.stringify(title)
    end
  end

  local input = quarto.doc.input_file
  local dir = pandoc.path.directory(input)
  if pandoc.path.filename(input) == "лабораторная.qmd" then
    if is_ipynb() then
      doc.blocks:insert(1, pandoc.Para({
        pandoc.Strong({pandoc.Str("Заготовка к лабораторной работе.")}), pandoc.Space(),
        pandoc.Str("Текст задания — тот же, что на "),
        pandoc.Link({pandoc.Str("странице работы")}, page_url()),
        pandoc.Str(". Окружение: "),
        pandoc.Link({pandoc.Code("requirements.txt")}, site_url("../requirements.txt")),
        pandoc.Str("."),
      }))
    else
      doc.blocks:insert(1, pandoc.Div({
        pandoc.Para({
          pandoc.Strong({pandoc.Str("Заготовка:")}), pandoc.Space(),
          pandoc.Str("ноутбук Jupyter — ссылка «Jupyter» справа, в блоке «Другие форматы»."
            .. " На этой странице — текст задания и код заготовки; выполняйте работу в ноутбуке."
            .. " Окружение: "),
          pandoc.Link({pandoc.Code("requirements.txt")}, "../requirements.txt"),
          pandoc.Str("."),
        })
      }, pandoc.Attr("", {"callout-note"}, {appearance = "simple"})))
    end
  end
  if file_exists(pandoc.path.join({dir, "примеры.py"})) then
    if is_ipynb() then
      doc.blocks:insert(1, pandoc.Para({
        pandoc.Strong({pandoc.Str("Ноутбук к лекции.")}), pandoc.Space(),
        pandoc.Str("Текст и формулы — те же, что на "),
        pandoc.Link({pandoc.Str("странице лекции")}, page_url()),
        pandoc.Str("; там же показан вывод всех ячеек. Ячейки выполняются по порядку сверху вниз"
          .. " (первая — подготовка: импорты и общие функции). Полная проверка утверждений лекции — "),
        pandoc.Link({pandoc.Code("примеры.py")}, site_url("примеры.py")),
        pandoc.Str(" (запуск: "), pandoc.Code("python примеры.py"), pandoc.Str(")."),
      }))
    else
      local note = pandoc.Div({
        pandoc.Para({
          pandoc.Strong({pandoc.Str("Код к лекции:")}), pandoc.Space(),
          pandoc.Link({pandoc.Code("примеры.py")}, "примеры.py"),
          pandoc.Str(" — численная проверка утверждений лекции. Запуск: "),
          pandoc.Code("python примеры.py"),
          pandoc.Str(" (нужны NumPy и SciPy)."),
        })
      }, pandoc.Attr("", {"callout-note"}, {appearance = "simple"}))
      doc.blocks:insert(1, note)
    end
  end
  return doc
end

local function Link(el)
  if is_ipynb() then
    local url = site_url(el.target)
    if url then el.target = url end
    return el
  end
end

return {
  {Pandoc = Pandoc},
  {Link = Link},
}
