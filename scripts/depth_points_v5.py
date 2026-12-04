"""Attach answer-point aliases to their exact lines in the original, hash-checked Depth PDF."""
from pathlib import Path
import pymupdf
from scripts.pdf_dataset_v3 import atomic_json,now
from scripts.pdf_dataset_v5 import OUT, ROOT
from paperlens.ranking.qasper import file_digest

DEPTH = "b156a023aa9a5e33bda60489962af809a67e748797d4357c790d063739fed2d7"
# One-based PDF page, zero-based PyMuPDF text lines, independently read before ranking.
QUESTIONS = [
 ("Q1","How are potentially unreliable pseudo-labels handled during training?",[
 ("ignore highest-loss regions per pseudo-labelled sample",[(6,51,52,"we ignore its top-n-largest-loss regions during training")]),
 ("mask 10 percent",[(6,52,52,"is set as 10%")]),
 ("these regions can contain noisy pseudo-labels",[(6,52,53,"them as potentially noisy pseudo labels")])]),
 ("Q2","Why is training on synthetic images alone insufficient?",[
 ("synthetic-to-real distribution shift",[(4,27,27,"distribution shift between synthetic and real images"),
 (5,41,42,"distribution shift directly transferring from synthetic training images to real test images is challenging"),
 (6,20,20,"mitigate the distribution shift")]),
 ("limited variety of real scenes",[(4,33,33,"Synthetic images have restricted scene coverage"),
 (5,20,21,"patterns of real test images are rarely presented in synthetic training images"),
 (6,22,23,"diversity of synthetic images is limited without including enough real-world scenes"),
 (6,20,20,"limited diversity of synthetic data")])]),
 ("Q3","What are the three stages in the training pipeline?",[
 ("train teacher on high-quality synthetic images",[(6,43,43,"train a reliable teacher model based on DINOv2-G purely on high-quality synthetic images"),
 (5,35,36,"based on DINOv2-G is initially trained purely on high-quality synthetic images"),(6,19,19,"train the most capable teacher on precise synthetic images")]),
 ("teacher pseudo-labels large-scale unlabeled real images",[(6,44,44,"produce precise pseudo depth on large-scale unlabeled real images"),
 (5,36,37,"assigns pseudo depth labels on unlabeled real images"),(6,20,21,"we annotate unlabeled real images with the teacher")]),
 ("students train on pseudo-labelled real images",[(6,45,45,"train final student models on pseudo-labeled real images for robust generalization"),
 (5,37,38,"our new models are solely trained with large scale and precisely pseudo-labeled images"),
 (6,21,21,"we train student models on high-quality pseudo-labeled images")])]),
 ("Q4","How many synthetic and real training images are used?",[
 ("595K synthetic",[(6,50,50,"five precise synthetic datasets 595K images"),(12,0,0,"Precise Synthetic Images 595K")]),
 ("62M pseudo-labelled real",[(6,51,51,"pseudo-labeled real datasets 62M images")])]),
 ("Q5","What is the size of DA-2K, and what is annotated?",[
 ("1K images",[(8,137,137,"annotate 1K images")]),("2K pixel pairs",[(8,137,137,"with 2K pixel pairs")]),
 ("relative depth between the two pixels",[(7,64,64,"decide their relative depth between them"),
 (7,68,69,"true relative depth"),(7,38,39,"annotation pipeline for relative depth between two points")])])
]

def freeze():
    path=OUT/'depth_labels.json'
    if path.exists():
        raise FileExistsError(path)
    pdf=ROOT/'.local/library/pdf'/(DEPTH+'.pdf')
    if file_digest(pdf)!=DEPTH:
        raise ValueError("Depth PDF mismatch")
    out=[]
    with pymupdf.open(pdf) as doc:
        for qid,q,points in QUESTIONS:
            answer=[]
            for point,refs in points:
                aliases=[]
                for page_num,first,last,quote in refs:
                    page=doc[page_num-1]
                    lines=[l for b in page.get_text("dict")["blocks"] if "lines" in b for l in b["lines"]]
                    if page_num==12 and "595K" in quote:
                        first=last=next(i for i,l in enumerate(lines) if "595K" in ''.join(s['text'] for s in l['spans']))
                    loc=[]
                    actual=[]
                    for line in lines[first:last+1]:
                        rect=pymupdf.Rect(line['bbox'])*page.rotation_matrix
                        loc.append({"page_index":page_num-1,"bbox":[rect.x0/page.rect.width,rect.y0/page.rect.height,rect.x1/page.rect.width,rect.y1/page.rect.height]})
                        actual.append(''.join(s['text'] for s in line['spans']))
                    aliases.append({"text":quote,"source_lines":actual,"mapping_status":"matched","locations":loc,"id":f"{qid}-{len(answer)}-{len(aliases)}"})
                answer.append({"point":point,"aliases":aliases})
            out.append({"id":qid,"text":q,"answer_points":answer})
    atomic_json(path,{"pdf_sha256":DEPTH,"label_source":"User-supplied development questions; assistant inspected exact source lines and recorded normalized verbatim aliases, no independent human adjudication.","created_utc":now(),"questions":out})

if __name__=="__main__":
    freeze()
