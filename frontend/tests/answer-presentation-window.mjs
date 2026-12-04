import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { expect } from '@playwright/test';
import { out, write, openBrowser, openDocument, choose, search, slow } from './answer-presentation-lib.mjs';

// Use the dimensions of the user's existing PaperLens document window. The
// automation runs in a separate browser context without changing that window.
const command = `
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type 'using System; using System.Runtime.InteropServices; public static class PaperLensDpi { [DllImport("user32.dll")] public static extern uint GetDpiForWindow(IntPtr hwnd); }'
$p=Get-Process | Where-Object {$_.MainWindowTitle -like 'PaperLens*' -and $_.ProcessName -in @('chrome','msedge')} | Select-Object -First 1
if (!$p) { throw 'No open PaperLens window' }
$window=[System.Windows.Automation.AutomationElement]::FromHandle($p.MainWindowHandle)
$match=New-Object System.Windows.Automation.PropertyCondition ([System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Document)
$document=$window.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$match)
if (!$document) { throw 'No accessible browser document' }
$bounds=$document.Current.BoundingRectangle
@{width=[int]$bounds.Width;height=[int]$bounds.Height;dpi=[PaperLensDpi]::GetDpiForWindow($p.MainWindowHandle);title=$document.Current.Name;process=$p.ProcessName} | ConvertTo-Json -Compress
`;
const actual=JSON.parse(execFileSync('powershell.exe',['-NoProfile','-Command',command],{encoding:'utf8',timeout:10000}));
const {browser,page,errors}=await openBrowser();
const results=[];
try {
  const viewport={width:Math.round(actual.width*96/actual.dpi),height:Math.round(actual.height*96/actual.dpi)};
  await page.setViewportSize(viewport);
  await openDocument(page,'A');
  await choose(page,'Precision',false);
  for(const id of ['A2','A3']) {
    const {body}=await search(page,id,'Precision',false);
    const panel=page.getByTestId('key-answer'),items=panel.locator('.answer-text');
    await expect(items.first()).toBeVisible(slow);
    const firstScreen=await items.evaluateAll(els=>els.map(el=>{
      const r=el.getBoundingClientRect();return r.top>=0 && r.bottom<=innerHeight && r.left>=0 && r.right<=innerWidth;
    }));
    expect(firstScreen.every(Boolean)).toBe(true);
    results.push({id,viewport,version:body.answer.version,items:await items.allInnerTexts(),firstScreen});
    await page.screenshot({path:resolve(out,'actual-window-'+id+'.png')});
  }
  expect(errors).toEqual([]);
} finally {
  await write(resolve(out,'actual-window.json'),{actual,results});
  await browser.close();
}
