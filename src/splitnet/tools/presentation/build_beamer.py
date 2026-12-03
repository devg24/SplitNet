"""Generate Beamer slides from the shared slides/source/content.json evidence outline."""
import json
from pathlib import Path
from splitnet._paths import PROJECT_ROOT
R = PROJECT_ROOT
def esc(s):
 for a,b in [('\\',r'\textbackslash{}'),('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')]:s=s.replace(a,b)
 return s.replace('→',r'$\rightarrow$').replace('×',r'$\times$').replace('α',r'$\alpha$').replace('−','-').replace('–','--').replace('·',r'$\cdot$').replace('’',"'").replace('≥',r'$\geq$').replace('—','---')

def main():
    S=json.loads((R/"slides/source/content.json").read_text())
    old=(R/'slides/source/main.tex').read_text();pre=old[:old.index(r'\begin{document}')]+r'\begin{document}'+'\n';out=[pre]
    for i,s in enumerate(S):
     if s['appendix'] and not S[i-1]['appendix']:out.append(r'\appendix')
     out.append(r'\begin{frame}{'+esc(s['title'])+'}')
     if s['table']:
      vals=s['table'];out.append(r'\small\begin{center}\begin{tabular}{'+'l'+'r'*(len(vals[0])-1)+'}'+r'\toprule')
      for j,row in enumerate(vals):out.append(' & '.join(esc(str(x)) for x in row)+r' \\'+(r'\midrule' if j==0 else ''))
      out.append(r'\bottomrule\end{tabular}\end{center}')
     if s['image']:out.append(r'\begin{center}\includegraphics[width=\textwidth,height=.50\textheight,keepaspectratio]{figures/'+s['image']+r'}\end{center}')
     if s['body']:
      out.append(r'\begin{itemize}\setlength\itemsep{3mm}')
      for text in s['body']:out.append(r'\item '+esc(text).replace('\n',r'\\'))
      out.append(r'\end{itemize}')
     if s['source']:out.append(r'\source{'+esc(s['source'])+'}')
     out.append(r'\end{frame}')
    out.append(r'\end{document}');(R/'slides/source/main.tex').write_text('\n'.join(out)+'\n');print('Slides:',len(S),'main:',sum(not s['appendix'] for s in S))


if __name__ == "__main__":
    main()
