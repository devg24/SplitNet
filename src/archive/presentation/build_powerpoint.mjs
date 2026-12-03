import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
import {author} from './author_powerpoint.mjs';
import {fileURLToPath} from 'node:url';
const root=fileURLToPath(new URL('../../../',import.meta.url)).replace(/\/$/,'');
const content=JSON.parse(await fs.readFile(root+'/slides/source/content.json','utf8'));
const presentation=Presentation.create({slideSize:{width:1280,height:720}});
await author({presentation,input:{items:content,root,start:0}});
await fs.mkdir(root+'/slides/.build',{recursive:true});
await (await PresentationFile.exportPptx(presentation)).save(root+'/slides/.build/candidate.pptx');
for(let i=0;i<presentation.slides.items.length;i++) {
 const slide=presentation.slides.items[i];
 const png=await presentation.export({slide,format:'png',scale:1});
 await fs.writeFile(`${root}/slides/.build/slide-${i+1}.png`,new Uint8Array(await png.arrayBuffer()));
}
console.log('Exported',presentation.slides.items.length,'slides');
