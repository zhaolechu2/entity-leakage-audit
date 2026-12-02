import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const root = process.cwd();
const outDir = path.join(root, 'journal_of_cheminformatics_submission', 'supplementary_tables');
const payload = JSON.parse(await fs.readFile(path.join(outDir, 'supplementary_tables_payload.json'), 'utf8'));

const wb = Workbook.create();
const font='Arial';
const navy='#000000', headerFill='#FFFFFF', headerText='#000000', text='#202020', grey='#5F6368';

function colName(n){ let s=''; while(n>0){ n--; s=String.fromCharCode(65+n%26)+s; n=Math.floor(n/26); } return s; }
function safe(v){ return v===null || v===undefined ? null : v; }

function styleBase(sheet, maxCol, maxRow){
  sheet.showGridLines=false;
  const used=sheet.getRange(`A1:${colName(maxCol)}${maxRow}`);
  used.format.font={name:font,size:9,color:text};
  used.format.verticalAlignment='center';
}

// Index sheet
const idx=wb.worksheets.add('Index');
idx.showGridLines=false;
idx.getRange('A2:D2').merge(); idx.getRange('A2').values=[[payload.title]];
idx.getRange('A2:D2').format.font={name:font,size:14,bold:true,color:navy};
idx.getRange('A3:D3').merge(); idx.getRange('A3').values=[[`Target journal: ${payload.target_journal}`]];
idx.getRange('A3:D3').format.font={name:font,size:9,italic:true,color:grey};
idx.getRange('A5:D5').values=[payload.index_columns];
idx.getRange('A5:D5').format={fill:headerFill,font:{name:font,size:9,bold:true,color:headerText},horizontalAlignment:'center',verticalAlignment:'center',borders:{bottom:{style:'medium',color:'#7B8794'}}};
idx.getRangeByIndexes(5,0,payload.index_rows.length,4).values=payload.index_rows;
idx.getRange(`A6:D${5+payload.index_rows.length}`).format.borders={insideHorizontal:{style:'thin',color:'#DCE3E9'},bottom:{style:'thin',color:'#DCE3E9'}};
idx.getRange(`A6:A${5+payload.index_rows.length}`).format.horizontalAlignment='center';
idx.getRange(`D6:D${5+payload.index_rows.length}`).format.numberFormat='#,##0';
idx.getRange('A:A').format.columnWidth=8; idx.getRange('B:B').format.columnWidth=22; idx.getRange('C:C').format.columnWidth=78; idx.getRange('D:D').format.columnWidth=12;
idx.freezePanes.freezeRows(5); styleBase(idx,4,5+payload.index_rows.length);

let sheetNo=0;
for(const spec of payload.sheets){
  sheetNo++;
  const sh=wb.worksheets.add(spec.name);
  sh.showGridLines=false;
  let row=2; let maxCol=1;
  sh.getRange(`A${row}:H${row}`).merge(); sh.getRange(`A${row}`).values=[[spec.sections[0].title.replace(/A\.|B\.|C\./,'')]];
  sh.getRange(`A${row}:H${row}`).format.font={name:font,size:14,bold:true,color:navy}; row+=2;
  for(let si=0;si<spec.sections.length;si++){
    const sec=spec.sections[si];
    if(si>0){ sh.getRange(`A${row}:H${row}`).merge(); sh.getRange(`A${row}`).values=[[sec.title]]; sh.getRange(`A${row}:H${row}`).format={fill:'#FFFFFF',font:{name:font,size:11,bold:true,color:navy},borders:{bottom:{style:'thin',color:'#AAB4BE'}}}; row++; }
    sh.getRange(`A${row}:H${row}`).merge(); sh.getRange(`A${row}`).values=[[sec.note]]; sh.getRange(`A${row}:H${row}`).format.font={name:font,size:8,italic:true,color:grey}; row++;
    sh.getRange(`A${row}:H${row}`).merge(); sh.getRange(`A${row}`).values=[[`Source: ${sec.sources.join('; ')}`]]; sh.getRange(`A${row}:H${row}`).format.font={name:font,size:7,color:grey}; row++;
    const ncol=sec.columns.length; maxCol=Math.max(maxCol,ncol);
    sh.getRangeByIndexes(row-1,0,1,ncol).values=[sec.columns];
    sh.getRangeByIndexes(row-1,0,1,ncol).format={fill:headerFill,font:{name:font,size:8,bold:true,color:headerText},horizontalAlignment:'center',verticalAlignment:'center',wrapText:true,borders:{bottom:{style:'medium',color:'#7B8794'}}};
    const headerRow=row; row++;
    const rows=sec.rows.map(r=>r.map(safe));
    if(rows.length){
      sh.getRangeByIndexes(row-1,0,rows.length,ncol).values=rows;
      const body=sh.getRangeByIndexes(row-1,0,rows.length,ncol);
      body.format.borders={insideHorizontal:{style:'thin',color:'#E2E8EE'}};
      body.format.verticalAlignment='center';
      // Numeric columns receive compact scientific formatting.
      for(let c=0;c<ncol;c++){
        const numeric=rows.filter(r=>r[c]!==null).every(r=>typeof r[c]==='number');
        if(numeric){
          const header=String(sec.columns[c]).toLowerCase();
          const isCount=/^(n|repeat|iteration|positive|negative)$|^n_|count|compounds|genes|runs|shared|overlap|bootstraps/.test(header);
          sh.getRangeByIndexes(row-1,c,rows.length,1).format.numberFormat=isCount ? '#,##0' : '0.000';
        }
      }
      row+=rows.length;
    }
    row+=2;
  }
  styleBase(sh,maxCol,row);
  sh.getRange(`A:${colName(maxCol)}`).format.autofitColumns();
  for(let c=0;c<maxCol;c++){
    const cr=sh.getRange(`${colName(c+1)}:${colName(c+1)}`);
    // Bound extreme widths while preserving long method labels.
    if(c===0) cr.format.columnWidth=24;
  }
  sh.getRange(`A1:${colName(maxCol)}${row}`).format.autofitRows();
  sh.freezePanes.freezeRows(6);
}

wb.recalculate();
const overview=await wb.inspect({kind:'sheet',include:'id,name',maxChars:6000});
const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:300},summary:'final formula error scan'});
await fs.writeFile(path.join(outDir,'workbook_inspection.txt'),overview.ndjson+'\n'+errors.ndjson,'utf8');

const out=await SpreadsheetFile.exportXlsx(wb);
await out.save(path.join(outDir,'Supplementary_Tables_Journal_of_Cheminformatics.xlsx'));
console.log(path.join(outDir,'Supplementary_Tables_Journal_of_Cheminformatics.xlsx'));
