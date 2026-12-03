import fs from 'node:fs/promises';
export async function author({presentation,input}) {
 if(input.removeBlank) presentation.slides.delete(0);
 for (const [offset,d] of input.items.entries()) {
 const s=presentation.slides.add({width:1280,height:720});s.background.fill='#FFFFFF';
 const text=(value,x,y,w,h,size=25,bold=false,color='#142B3C')=>{const sh=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});sh.text=value;sh.text.style={fontFamily:'Arial',fontSize:size,bold,color};return sh;};
 text(d.title,64,35,1152,104,37,true);
 let bodyTop=175;
 if(d.table){const nr=d.table.length,nc=d.table[0].length;const height=nr>=7?340:Math.min(300,nr*58);const widths=nc===2?[360,792]:nc===3?[530,310,312]:nc===4?[410,245,245,252]:[335,145,224,224,224];
 const t=s.tables.add({rows:nr,columns:nc,left:64,top:160,width:1152,height,columnWidths:widths,values:d.table});
 t.borders.assign({style:'solid',fill:'#D9E1E6',width:1});
 for(let r=0;r<nr;r++)for(let c=0;c<nc;c++){const cell=t.getCell(r,c);cell.fill=r===0?'#E8F0F2':'#FFFFFF';cell.text.style={fontFamily:'Arial',fontSize:nc>=5?21:23,bold:r===0,color:'#142B3C'};}
 bodyTop=160+height+24;
 }
 if(d.image){s.images.add({blob:new Uint8Array(await fs.readFile(input.root+'/slides/source/figures/'+d.image)),contentType:'image/png',position:{left:64,top:145,width:1152,height:395},fit:'contain',alt:d.title});bodyTop=555;}
 if(d.body?.length){const gap=d.image?45:d.table?64:120;d.body.forEach((b,j)=>text(b,70,bodyTop+j*gap,1130,d.image?48:d.table?64:110,d.image?23:d.table?24:30));}
 text(d.source??'',64,668,1080,28,14,false,'#52616A');text(String(input.start+offset+1),1170,668,50,28,14);
 s.speakerNotes.text=(d.notes??'')+'\nSources: '+(d.source??'')+'\nCorresponding report sections follow the same three contributions.';
 }
 return {count:presentation.slides.items.length};
}
