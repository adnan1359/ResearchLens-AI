# Git Commands to Push arxiv_researcher Work

## Step-by-Step Commands

### 1. Stage the new files (including all subfolders)
```bash
git add -A
```
**OR explicitly add arxiv_researcher folder:**
```bash
git add arxiv_researcher/
```

### 2. Commit all changes with clear message
```bash
git commit -m "feat: implement ArXiv RAG foundation with demo mode

- Create app/ module structure (main.py, config.py, database.py, retriever.py)
- Implement document chunking strategies (chunker.py)
- Setup ArXiv API integration layer (arxiv_source.py)
- Add configuration management from .env
- Enable CLI demo mode with mock data fallback
- Create comprehensive documentation in README.md"
```

### 3. Push to main branch
```bash
git push origin main
```

**OR if pushing to master:**
```bash
git push origin master
```

---

## Alternative: Stash First (if you want to commit later)

If you prefer to stash changes until you're ready to commit:
```bash
git stash push -m "ArXiv RAG foundation work"
# Then later run: git stash pop
```

---

## Quick Summary Commands

```bash
# Stage everything
git add -A && \
git commit -m "feat: ArXiv RAG foundation with demo mode\n- Create app/ modules\n- Implement chunker and retriever\n- Add configuration layer\n- Enable CLI with mock data" && \
git push origin main
```

Replace `main` with `master` if needed based on your remote branch name.