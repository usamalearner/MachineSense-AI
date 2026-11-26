# Exports the report (.docx) and slides (.pptx) to PDF using the installed Microsoft Office.
param([string]$Root = (Split-Path -Parent $PSScriptRoot))
$docx = Join-Path $Root "reports\MachineSense_AI_Research_Report.docx"
if (Test-Path $docx) {
  $w = New-Object -ComObject Word.Application; $w.Visible = $false
  $d = $w.Documents.Open($docx)
  $d.Fields.Update() | Out-Null
  foreach ($t in $d.TablesOfContents) { $t.Update() }
  $d.Save()
  $d.ExportAsFixedFormat((Join-Path $Root "reports\MachineSense_AI_Research_Report.pdf"), 17)
  Write-Output ("Report pages: " + $d.ComputeStatistics(2))
  $d.Close(0); $w.Quit()
}
$pptx = Join-Path $Root "presentations\MachineSense_AI_Presentation.pptx"
if (Test-Path $pptx) {
  $p = New-Object -ComObject PowerPoint.Application
  $pr = $p.Presentations.Open($pptx, 1, 0, 0)
  $pr.SaveAs((Join-Path $Root "presentations\MachineSense_AI_Presentation.pdf"), 32)
  Write-Output ("Slides: " + $pr.Slides.Count)
  $pr.Close(); $p.Quit()
}
