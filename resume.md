---
layout: page
title: Resume
permalink: /resume/
---

**Kyle Stone**  
AI/ML Systems Engineer · Mechanistic Interpretability Researcher · Security Architect  
Louisville, Kentucky, United States

[Download PDF]({{ "/assets/Kyle_Stone_Resume.pdf" | relative_url }}) · [kylestoneresume@gmail.com](mailto:kylestoneresume@gmail.com) · [logprobs.top](https://logprobs.top) · [GitHub](https://github.com/data2json) · [Hugging Face](https://huggingface.co/essobi) · [LinkedIn](https://www.linkedin.com/in/thekylestone/)

---

## Profile

Hands-on AI/ML systems engineer, researcher, and technical leader with **25+ years** across bare-metal systems, large-scale security architecture, and data engineering. Currently focused on small-model post-training (RLVR/GRPO), mechanistic interpretability, custom inference backends, and on-premise enterprise LLM deployment. Previously led high-scale security engineering at Salesforce (1T+ event streams), founded the security consulting practice and Tradecraft Labs at RedLegg, and built fraud detection and incident response programs at Discover Financial Services.

## Selected AI/ML Research & Open-Source Systems

- **DecisionEngine** ([GitHub](https://github.com/data2json/DecisionEngine) · [HF FP8](https://huggingface.co/essobi/Intern-Decision-4B-FP8)): Air-gappable structured decision runtime with a compiled `.de` DSL, continuous GPU batching, HITL review queue, and enterprise governance; quantized `Intern-Decision-4B` to FP8 (`-36.6%` size, `90.09%` macro accuracy beating BF16, `40.5 q/s` on one RTX 4090).
- **KeyStone-0.8B & Single-GPU RLVR** ([HF Collection](https://huggingface.co/collections/essobi/keystone-single-pass-qag-verifier-suite-6b2c2816be0260f4ebdf2819) · [Write-up]({{ "/2026/12/all-i-wanted-for-xmas-was-to-touch-the-frontier/" | relative_url }})): Open-sourced 14 single-pass rubric verifiers sharing one `Qwen3.5-0.8B` backbone in under `2 GiB` VRAM; paired with colocated vLLM and Dr. GRPO on a single RTX 4090 to hit **SOTA** for `Qwen3.5-0.8B` (non-thinking, greedy), lifting full GSM8K accuracy from **53.53% to 67.63%**.
- **Zero-VRAM C99 Router & NorthernStar** ([qwen-l10](https://github.com/data2json/qwen-l10) · [NorthernStar](https://github.com/data2json/NorthernStar)): Extracted a 16D prompt-routing manifold from `Qwen3.5-4B` on CPU (`0` GPU memory), powering a `7.5 µs` pure C99 router and a training-free synthetic data generator that cut duplicate collisions from **98% to 16.7%**.
- **Semantic Gravity Fields (SGF)** ([GitHub](https://github.com/data2json/sgf) · [Write-up]({{ "/2026/12/semantic-gravity-fields-128k-in-16mb-vram/" | relative_url }})): Clean-room PyTorch + custom **vLLM** attention backend for fixed-memory long-context KV-cache compression (`16.63 MB` resident KV footprint, flat VRAM out to 128K tokens).

## Experience

### Chief Technology Officer — NetThunder
*October 2023 – Present · Louisville Metropolitan Area*
- Lead technical strategy, AI/ML architecture, and on-premise enterprise LLM deployment for NetThunder.com.
- Design and train small dense language models, post-training pipelines (RLVR/GRPO, LoRA, QAG verifiers), and bare-metal/HPC inference infrastructure tailored for air-gapped and on-prem enterprise environments.
- Advise executive and engineering teams on AI automation, LLMOps, and security architecture.

### Senior Security Engineer — Salesforce
*November 2017 – November 2023*
- Led security engineering and large-scale detection analytics across **1T+ event streams** supporting Salesforce and Heroku infrastructure.
- Architected and operated high-throughput data and ML pipelines (Splunk, PostgreSQL, MapReduce, OLAP/OLTP, statistical analytics, KDD) and async Python microservices following 12-Factor and DDD principles.
- Drove DefSecOps, DataSecOps, and SecOps initiatives bridging security operations, platform engineering, and automated threat detection.

### Managing Consultant of Assessment & Practice Founder — RedLegg / Tradecraft Labs
*October 2014 – October 2017*
- Founded and scaled RedLegg's security consulting branch and **Tradecraft Labs** as Practicing Manager and Partner.
- Directed enterprise penetration testing, vulnerability assessments, and adversarial security engagements across regulated industries (PCI-DSS, ISO 27001).

### Sr. Security Analyst (Ethical Hacking) — Discover Financial Services
*November 2013 – October 2014*
- Built and executed fraud detection, incident response, and SWAT emergency remediation capabilities for financial systems.
- Conducted black-box analysis, application security (AppSec) assessments, and network perimeter security reviews.

### Sr. Network Security Architect / Information Security Analyst V — Appriss
*December 2010 – November 2013*
- Architected enterprise network security controls including DLP, IPS, VPN, and firewall infrastructure, alongside open-source FIPS-140-2 and VoIP/telco security engineering.
- Led incident/intrusion response, vulnerability assessments, OWASP application security, and configuration/code remediation.

### Platform Architect — Smoothstone IP Communications
*May 2002 – December 2010*
- Senior R&D engineer architecting custom SIP/H.323 multi-endpoint least-cost soft-routing platforms (Cisco CallManager, Asterisk, FreeSwitch, OpenSIPS, BroadSoft M6, Tekelec, E911, CALEA Intercept).
- Built embedded ARM/MIPS platforms, FreeBSD Tinderbox build systems, HID VertX SDK integrations, and real-time call-fraud detection and intrusion response systems.

### Earlier Experience
- **Chief Security & Incident Response Officer — Hosting.com** *(Dec 2001 – May 2002)*: Established the incident response program, patch management, and system integrity controls; advised executive leadership.
- **Senior Unix System Engineer — Win.Net Internet** *(Feb 1998 – Dec 2001)*: Tuned and maintained 40+ FreeBSD servers and NetApp F-series filers; wrote custom anti-spam, mail (SMTP/POP3), LDAP, MySQL, and security tooling.

## Technical Skills

- **AI/ML & Interpretability:** PyTorch, vLLM, Triton, RLVR / GRPO, LoRA / PEFT, QAG Verifiers, Mechanistic Interpretability, Residual-Stream & Jacobian Analysis, Synthetic Data (DPP), LLMOps, On-Prem Deployment
- **Systems & Languages:** Python (async), C99, SQL (PostgreSQL, MySQL), FreeBSD / Linux, HPC & GPU Infrastructure, Microservices, Containerization, Embedded ARM/MIPS, VoIP / SIP
- **Security & Data:** Detection Engineering (1T+ events), Splunk, SIEM, AppSec (OWASP), Penetration Testing, Fraud Detection & Incident Response, DefSecOps / DataSecOps, PCI-DSS, ISO 27001, FIPS-140-2

## Community & Education

- **Security Community:** Active participant and contributor across CircleCityCon, BSides, DEF CON, DerbyCon, and HAK4KIDZ.
- **Prossor Vocational** *(1994 – 1996)* — 1080-Hour Programming Certificate
