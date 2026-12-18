# Independent survey-package verification; compares point estimates and standard errors.
# Run from repository root after scripts/analyze.py and scripts/export_for_r.py.
library(survey)
options(survey.use_rcpp=TRUE)
args <- commandArgs(trailingOnly=TRUE)
years <- if(length(args)==0) c(2019,2023) else as.integer(args)
stopifnot(length(years)>0, !anyNA(years), all(years %in% c(2019,2023)), !anyDuplicated(years))
dir.create("results",showWarnings=FALSE)
capture.output(sessionInfo(),file="results/r_sessionInfo.txt")
log_progress <- function(...) { cat(format(Sys.time(),"%Y-%m-%d %H:%M:%S %Z"), ..., "\n"); flush.console() }
ref <- read.csv('results/associations.csv')
vars <- c('sex','education','income','race','employment','marital','state','smoking','alcohol','diabetes','heart_attack','heart_disease','stroke','arthritis','asthma','kidney','depression','walking','cognitive','errands')
rows <- list(); i <- 0
for (yr in years) {
 log_progress("Reading data:",yr)
 d <- read.csv(gzfile(sprintf('work/harmonized_%d.csv.gz',yr)))
 for(v in vars) d[[v]] <- factor(d[[v]])
 d$agez <- (d$age-50)/20; d$bmiz <- (d$bmi-27)/10
 d$neutral <- factor(ifelse(is.na(d$strength),NA,ifelse(d$strength==0,0,ifelse(d$strength<1.75,1,ifelse(d$strength<=2.25,2,ifelse(d$strength<=4,3,4))))),levels=0:4)
 d$month <- as.numeric(d$rawstrength==230)
 d$state_stratum <- interaction(d$state,d$stratum,drop=TRUE)
 log_progress("Constructing full survey design:",yr)
 des <- svydesign(ids=~psu,strata=~state_stratum,weights=~weight,data=d,nest=TRUE)
 log_progress("Survey design ready:",yr)
 df_full <- degf(des)
 # Counts refer to original sample PSUs; domain-only lonely PSUs are not adjusted.
 full_psu_counts <- table(unique(d[c("state_stratum","psu")])$state_stratum)
 full_psu_counts <- full_psu_counts[full_psu_counts>0]
 full_factor <- sqrt(length(full_psu_counts)/sum(full_psu_counts>1))
 rhs <- paste(c(vars,'agez','I(agez^2)','bmiz','I(bmiz^2)','aerobic'),collapse='+')
 for (spec in c('primary_full','weekly_only','exact7_regression')) {
  for (out in if(spec=='primary_full') c('mental_days','fmd') else 'mental_days') {
   term <- if(spec=='exact7_regression') 'month' else 'neutral'
   f <- as.formula(paste(out,'~',term,'+',rhs)); ok <- complete.cases(model.frame(f,data=d,na.action=na.pass))
   if(spec=='weekly_only') ok <- ok & (!is.na(d$rawstrength) & (d$rawstrength==888 | d$rawstrength>=101 & d$rawstrength<=121))
   if(spec=='exact7_regression') ok <- ok & d$rawstrength %in% c(107,230) & !is.na(d$strength)
   r <- ref[ref$year==yr & ref$model==spec & ref$outcome==out,]
   stopifnot(nrow(r)==if(spec=='exact7_regression') 1L else 7L)
   log_progress('Preparing domain:',yr,spec,out,'n=',sum(ok))
   domain <- subset(des,ok)
   df_domain <- degf(domain)
   represented <- unique(as.character(d$state_stratum[ok]))
   original_counts <- full_psu_counts[represented]
   stopifnot(!anyNA(original_counts),sum(original_counts>1)>0)
   domain_factor <- sqrt(length(original_counts)/sum(original_counts>1))
   stopifnot(max(abs(r$se/r$se_singleton_remove-full_factor))<1e-7)
   log_progress("Singleton correction factors (full, domain):",full_factor,domain_factor)
   for(policy in c('remove','average','adjust')) {
    options(survey.lonely.psu=policy,survey.adjust.domain.lonely=FALSE)
    log_progress("Fitting:",yr,spec,out,policy)
    fit <- svyglm(f,design=domain,family=gaussian())
    b <- coef(fit); V <- vcov(fit)
    for(j in seq_len(nrow(r))) {
     contrast <- r$contrast[j]; L <- setNames(rep(0,length(b)),names(b))
     if(term=='month') L['month'] <- 1 else {bits <- strsplit(contrast,'_vs_')[[1]]; L[paste0('neutral',bits[1])] <- 1; if(bits[2]!='0') L[paste0('neutral',bits[2])] <- -1}
     est <- sum(L*b); se <- sqrt(drop(t(L)%*%V%*%L)); expected <- if(policy=='remove') r$se_singleton_remove[j] else r$se[j]
     expected_matched <- if(policy=="remove") r$se_singleton_remove[j] else if(policy=="average") r$se_singleton_remove[j]*domain_factor else NA_real_
     i <- i+1; rows[[i]] <- data.frame(year=yr,model=spec,outcome=out,contrast=contrast,policy=policy,n=sum(ok),n_python=r$n[j],estimate_R=est,estimate_python=r$estimate[j],abs_delta=abs(est-r$estimate[j]),se_R=se,se_python=expected,se_relative_delta=abs(se-expected)/expected,df_full=df_full,df_domain=df_domain,df_residual=fit$df.residual,full_factor=full_factor,domain_factor=domain_factor,se_python_matched=expected_matched,se_relative_delta_matched=abs(se-expected_matched)/expected_matched)
    }
    write.csv(do.call(rbind,rows),"results/r_validation.csv",row.names=FALSE)
    log_progress("Saved:",yr,spec,out,policy,"total contrasts:",i)
    rm(fit,V,b); invisible(gc())
   }
   rm(domain); invisible(gc())
  }
 }
 rm(des,d); invisible(gc())
}
a <- do.call(rbind,rows);write.csv(a,'results/r_validation.csv',row.names=FALSE);capture.output(sessionInfo(),file='results/r_sessionInfo.txt')
# Domain handling can change average/adjust SEs; enforce numerical point agreement and zero-singleton comparison.
stopifnot(nrow(a)==66L*length(years),all(a$n==a$n_python),all(is.finite(a$estimate_R)),all(is.finite(a$se_R)),max(a$abs_delta)<1e-7)
stopifnot(max(a$se_relative_delta[a$policy=='remove'])<0.01)
# Preserve the original full-design comparison in se_relative_delta.
# For average, compare the same domain-specific convention, without relaxing the 1% gate.
# The adjust policy is a separate sensitivity analysis, not a Python equivalent.
stopifnot(all(is.finite(a$se_relative_delta_matched[a$policy %in% c("remove","average")])))
stopifnot(max(a$se_relative_delta_matched[a$policy=="average"])<0.01)

log_progress("All validation gates passed for:",paste(years,collapse=","))
